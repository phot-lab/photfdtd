"""Exact 16-bit CUDA material IDs and a shared table of three inverse coefficients.

PyTorch has limited indexing support for uint16. The int16 storage is read as
unsigned short in CUDA and decoded explicitly for NumPy and PyTorch reads.
"""

import os

import numpy as np


_LIMIT = 1 << 16
_CHUNK = 65536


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
        grid._material_ids = torch.zeros(grid.shape, device=value.device, dtype=torch.int16)
        grid._material_table = inverse.reshape(1, 1).expand(1, 3).clone()
        return True
    encoded = _encode(inverse, None)
    if encoded is None:
        return False
    ids, table = encoded
    grid._material_ids = ids.expand(grid.shape).contiguous()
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
    codes = torch.empty(len(values), device=values.device, dtype=torch.int16)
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
    destination = grid._material_ids[region]
    torch.where(selected, ids, destination, out=destination)
    grid._material_table = table
    return True


def expand(ids, table):
    """Read just the selected cells, limiting temporary 64-bit gather indices."""
    if isinstance(ids, (np.ndarray, np.generic)):
        return table[ids.view(np.uint16)]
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
