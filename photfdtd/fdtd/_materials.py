"""Exact adaptive-width CUDA material IDs and a shared table of three inverse coefficients.

Tables up to 256 entries use uint8. Larger tables use int16 storage for
PyTorch compatibility, decoded as unsigned indices for material lookups.
"""

import os

import numpy as np


_LIMIT = 1 << 16
_CHUNK = 65536


def positive_min(value, name):
    """Validate instantaneous, passive, diagonal material coefficients."""
    if hasattr(value, "detach"):
        if value.is_complex():
            raise ValueError(f"Complex {name} requires a causal material model")
        minimum, maximum = float(value.min()), float(value.max())
    else:
        value = np.asarray(value)
        if np.iscomplexobj(value):
            raise ValueError(f"Complex {name} requires a causal material model")
        minimum, maximum = float(value.min()), float(value.max())
    if not np.isfinite(maximum) or not minimum > 0:
        raise ValueError(f"{name} must be finite and positive")
    return minimum


def initialize(grid, permittivity):
    """Build a packed grid without allocating three coefficients per cell."""
    if (not getattr(grid.E, "is_cuda", False)
            or os.environ.get("PHOTFDTD_CUDA_MATERIALS") == "0"
            or os.environ.get("PHOTFDTD_CUDA") == "0"):
        return False
    import torch

    if grid.E.dtype not in (torch.float32, torch.float64):
        return False
    value = torch.as_tensor(permittivity, device=grid.E.device, dtype=grid.E.dtype)
    inverse = torch.ones_like(value) / value
    if inverse.numel() == 1:
        grid._material_ids = torch.zeros((1, 1, 1), device=value.device, dtype=torch.uint8)
        grid._material_table = inverse.reshape(1, 1).expand(1, 3).clone()
        return True
    encoded = _encode(inverse, None)
    if encoded is None:
        return False
    ids, table = encoded
    ids.expand(grid.shape)  # validate broadcasting to the simulation domain
    grid._material_ids = ids.reshape((1,) * (3 - ids.ndim) + tuple(ids.shape))
    grid._material_table = table
    return True


def _encode(inverse, table):
    """Deduplicate bitwise, bounding the temporary CPU working set by chunk size."""
    import torch

    width = inverse.shape[-1] if inverse.ndim else 1
    if width not in (1, 3) or not inverse.numel():
        return None
    values = inverse.reshape(-1, width)
    rows = [] if table is None else [row.tobytes() for row in table.detach().cpu().numpy()]
    lookup = {row: i for i, row in enumerate(rows)}
    code_dtype = torch.uint8 if len(rows) <= 256 else torch.int16
    codes = torch.empty(len(values), device=values.device, dtype=code_dtype)
    for start in range(0, len(values), _CHUNK):
        block = values[start:start + _CHUNK].detach().cpu().numpy()
        records = np.ascontiguousarray(block).view(np.dtype((np.void, block.itemsize * width)))
        unique, indices = np.unique(records.ravel(), return_inverse=True)
        mapping = np.empty(len(unique), dtype=np.uint16)
        for i, record in enumerate(unique):
            key = record.tobytes() * (3 if width == 1 else 1)
            if key not in lookup:
                if len(rows) == _LIMIT:
                    return None
                lookup[key] = len(rows)
                rows.append(key)
            mapping[i] = lookup[key]
        if len(rows) > 256 and codes.dtype == torch.uint8:
            wider = torch.empty_like(codes, dtype=torch.int16)
            wider[:start].copy_(codes[:start])
            codes = wider
        codes[start:start + len(block)].copy_(torch.from_numpy(mapping[indices].view(np.int16)))
    if table is None or len(rows) != len(table):
        data = np.frombuffer(b"".join(rows), dtype=block.dtype).reshape(-1, 3).copy()
        table = torch.as_tensor(data, device=values.device)
    return codes.reshape(inverse.shape[:-1]), table


def assign(grid, region, selected, inverse):
    """Commit only after encoding succeeds. Overflow falls back to dense storage."""
    import torch

    if inverse.dtype != grid._material_table.dtype or inverse.device != grid._material_table.device:
        return False
    encoded = _encode(inverse, grid._material_table)
    if encoded is None:
        return False
    ids, table = encoded
    # Keep only one cross-section along invariant axes. Confirm that the
    # winning mask agrees everywhere, including overlaps and user priorities.
    old = grid._material_ids
    if len(table) > 256 and old.dtype == torch.uint8:
        old = old.to(torch.int16)
    if old.shape != grid.shape:
        extent = (1,) * (3 - ids.ndim) + tuple(ids.shape)
        shape = tuple(1 if current == size == 1 and span == n else n
                      for current, size, span, n in zip(old.shape, extent, selected.shape, grid.shape))
        if shape != grid.shape:
            sample = selected[tuple(slice(0, n) for n in shape)]
            if torch.equal(selected, sample.expand_as(selected)):
                selected = sample
            else:
                shape = grid.shape
        old = old.expand(shape).contiguous()
    destination = old[region]
    torch.where(selected, ids, destination, out=destination)
    grid._material_ids = old
    grid._material_table = table
    return True


def expand(ids, table):
    """Read just the selected cells, limiting temporary 64-bit gather indices."""
    if isinstance(ids, (np.ndarray, np.generic)):
        return table[ids if ids.dtype == np.uint8 else ids.view(np.uint16)]
    import torch

    flat = ids.reshape(-1)
    result = table.new_empty((flat.numel(), 3))
    for start in range(0, flat.numel(), _CHUNK):
        selected = flat[start:start + _CHUNK].long().bitwise_and_(_LIMIT - 1)
        torch.index_select(table, 0, selected, out=result[start:start + _CHUNK])
    return result.reshape(*ids.shape, 3)


def minimum(ids, table):
    """Ignore unused table entries left by overlapping, higher-priority media."""
    if isinstance(ids, np.ndarray):
        active = np.zeros(_LIMIT, dtype=bool)
    else:
        import torch
        active = torch.zeros(_LIMIT, dtype=torch.bool, device=ids.device)
    flat = ids.reshape(-1)
    for start in range(0, len(flat), _CHUNK):
        block = flat[start:start + _CHUNK]
        # Negative signed IDs wrap into the top half of this 65536-entry mask.
        active[block if isinstance(block, np.ndarray) else block.long()] = True
    return table[active[:len(table)]].min()


def _chunks(region, values):
    """Bound inversion, run detection and code lookup even for broad planes."""
    shape = values.shape[:3]
    if np.prod(shape) <= _CHUNK:
        yield region,values
        return
    a = max(range(3),key=shape.__getitem__)
    cut = shape[a]//2
    base = region[a].start
    for lo,hi in ((0,cut),(cut,shape[a])):
        part = list(region)
        part[a] = slice(base+lo,base+hi)
        view = [slice(None)]*3
        view[a] = slice(lo,hi)
        yield from _chunks(tuple(part),values[tuple(view)])


def _codes(inverse, rows):
    """Encode exact component triples on the host before a single GPU copy.

    A broad uniform layer contributes only a few runs, even if it spans
    millions of voxels. Do not sort or transfer all three dense columns.
    """
    word = np.dtype((np.void,3*inverse.itemsize))
    flat = inverse.reshape(-1,3).view(word).ravel()
    change = np.empty(len(flat),bool)
    change[0] = True
    change[1:] = flat[1:]!=flat[:-1]
    values, reverse = np.unique(flat[change],return_inverse=True)
    codes = np.empty(len(values),np.uint16)
    for i,value in enumerate(values):
        key = value.tobytes()
        idx = rows.get(key)
        if idx is None:
            idx = len(rows)
            if idx==_LIMIT:
                return None
            rows[key] = idx
        codes[i] = idx
    runs = codes[reverse.ravel()]
    full = runs[change.cumsum(dtype=np.int32)-1]
    return full.view(np.int16).reshape(inverse.shape[:-1])


def load_diagonal(grid,blocks):
    """Initialize a new grid with nonoverlapping tiles of real relative ε.

    Each input is (three spatial slices, host array of shape (*tile,3)).
    The caller must discard the new grid if construction fails. No field
    update, time-step change or averaging is performed here. Use the same
    rounded reciprocal on CPU, JIT and GPU, including dense fallback.
    """
    if grid.time_steps_passed or grid.objects or grid.sources:
        raise ValueError("Initialize diagonal media before sources or stepping")
    numpy_grid = isinstance(grid.E,np.ndarray)
    dtype = np.float32 if "float32" in str(grid.E.dtype) else np.float64
    dense = grid._inverse_permittivity
    packed = grid._material_ids is not None
    if not numpy_grid:
        import torch
    if packed:
        # A zero code is safe in not-yet-filled tiles on dense fallback.
        ids = torch.zeros(grid.shape,dtype=torch.uint8,device=grid.E.device)
        rows = {}
        def install_table():
            table = np.frombuffer(b"".join(rows),dtype=dtype).reshape(-1,3).copy()
            grid._material_ids = ids
            grid._material_table = torch.as_tensor(table,device=ids.device)

    # Geometry produces slabs along a fixed axis (not necessarily X).
    # A 1D counter proves full coverage without a second voxel mask.
    covered = None
    axis = None
    for region,values in blocks:
        if (len(region)!=3 or any(not isinstance(s,slice) or s.step not in (None,1)
                                  for s in region)):
            raise ValueError("Expected three unit-stride region slices")
        if any((s.start is not None and not 0 <= s.start < n)
               or (s.stop is not None and not 0 < s.stop <= n)
               for n,s in zip(grid.shape,region)):
            raise ValueError("Material block outside the grid")
        region = tuple(slice(*s.indices(n)[:2]) for n,s in zip(grid.shape,region))
        shape = tuple(s.stop-s.start for s in region)
        values = np.asarray(values)
        if (min(shape)<1 or values.shape!=(*shape,3) or values.dtype.kind not in "fiu"):
            raise ValueError("Invalid diagonal material block")
        if axis is None:
            axis = next((i for i,n in enumerate(shape) if n!=grid.shape[i]),0)
            covered = np.zeros(grid.shape[axis],bool)
        if (any(n!=grid.shape[i] for i,n in enumerate(shape) if i!=axis)
                or covered[region[axis]].any()):
            raise ValueError("Expected disjoint full slabs on one axis")
        covered[region[axis]] = True
        grid._check_cfl(values)
        for part,eps in _chunks(region,values):
            inverse = np.ascontiguousarray(np.divide(1.,eps,dtype=np.float64),dtype=dtype)
            if not np.isfinite(inverse).all() or inverse.min()<=0:
                raise ValueError("Inverse permittivity outside the backend precision range")
            if packed:
                codes = _codes(inverse,rows)
                if codes is not None:
                    if len(rows) > 256 and ids.dtype == torch.uint8:
                        ids = ids.to(torch.int16)
                    ids[part].copy_(torch.from_numpy(codes))
                    continue
                # Never approximate closely spaced levels to fit uint16.
                install_table()
                dense = grid.inverse_permittivity
                packed = False
                del ids,rows
            if numpy_grid:
                dense[part] = inverse
            else:
                dense[part].copy_(torch.from_numpy(inverse))
    if covered is None or not covered.all():
        raise ValueError("Incomplete diagonal material distribution")
    if packed:
        install_table()
    grid._refresh_planes = True
