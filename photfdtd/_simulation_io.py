"""Streaming, versioned HDF5 checkpoints for the high-level Grid."""

import io
import os
import pickle
import tempfile

import h5py
import numpy as np


_FORMAT_VERSION = 2
_CHUNK_BYTES = 2 * 1024 * 1024


def _numpy(array):
    if isinstance(array, np.ndarray):
        return array
    return array.detach().cpu().numpy()


def _write_array(file, name, array):
    """Transfer bounded chunks even when a single grid plane exceeds the budget."""
    if not array.shape or not all(array.shape):
        file.create_dataset(name, data=_numpy(array))
        return
    dtype = _numpy(array[:0]).dtype
    chunk = list(array.shape)
    while np.prod(chunk) * dtype.itemsize > _CHUNK_BYTES:
        axis = int(np.argmax(chunk))
        chunk[axis] = (chunk[axis] + 1) // 2
    dataset = file.create_dataset(name, shape=tuple(array.shape), dtype=dtype,
                                  compression="gzip", chunks=tuple(chunk))
    for region in dataset.iter_chunks():
        dataset[region] = _numpy(array[region])


class _MetadataSink:
    """File-like destination for Pickler's incremental writes."""

    def __init__(self, file):
        self.metadata = file.create_dataset("metadata", shape=(0,), maxshape=(None,),
                                            dtype="u1", compression="gzip")

    def write(self, data):
        values = np.frombuffer(data, dtype=np.uint8)
        start = self.metadata.size
        self.metadata.resize(start + values.size, axis=0)
        self.metadata[start:] = values


class _CheckpointWriter(pickle.Pickler):
    """Keep graph identity while storing numerical arrays outside the pickle."""

    def __init__(self, file, grid):
        super().__init__(_MetadataSink(file), protocol=pickle.HIGHEST_PROTOCOL)
        self.file = file
        self.primary = {id(grid.E): "E", id(grid.H): "H"}
        if grid._material_ids is None:
            self.primary[id(grid.inverse_permittivity)] = "inverse_permittivity"
        else:
            self.primary[id(grid._material_ids)] = "material_ids"
            self.primary[id(grid._material_table)] = "material_table"
        self.arrays = {}

    def persistent_id(self, obj):
        key = id(obj)
        if key in self.arrays:
            return self.arrays[key][0]
        if isinstance(obj, np.ndarray):
            if obj.dtype.kind not in "biufc":
                return None
            if key not in self.primary and obj.nbytes < 65536:
                return None
        elif not (type(obj).__module__.startswith("torch") and hasattr(obj, "detach")):
            return None
        name = self.primary.get(key, f"arrays/{len(self.arrays)}")
        _write_array(self.file, name, obj)
        if not isinstance(obj, np.ndarray):
            self.file[name].attrs["torch_tensor"] = True
        # Retain the original reference to prevent id reuse during traversal.
        self.arrays[key] = (name, obj)
        return name


class _CheckpointReader(pickle.Unpickler):
    def __init__(self, file):
        super().__init__(io.BytesIO(file["metadata"][...]))
        self.file = file
        self.arrays = {}

    def persistent_load(self, name):
        if name not in self.arrays:
            dataset = self.file[name]
            self.arrays[name] = self._read_array(dataset)
        return self.arrays[name]

    @staticmethod
    def _read_array(dataset):
        from .fdtd.backend import NumpyBackend, backend

        if isinstance(backend, NumpyBackend) or not dataset.attrs.get("torch_tensor", False):
            return dataset[...]
        import torch

        # Preserve each tensor's original dtype, including integer index arrays.
        device = backend.zeros((0,)).device
        dtype = torch.from_numpy(np.empty(0, dtype=dataset.dtype)).dtype
        tensor = torch.empty(dataset.shape, dtype=dtype, device=device)
        if dataset.chunks is None:
            tensor.copy_(torch.from_numpy(dataset[...]))
        else:
            for region in dataset.iter_chunks():
                tensor[region].copy_(torch.from_numpy(dataset[region]))
        return tensor


def save_grid(grid):
    """Publish only a complete checkpoint, preserving the previous file on failure."""
    destination = os.path.join(grid.folder, "saved_grid.h5")
    with tempfile.NamedTemporaryFile(dir=grid.folder, suffix=".h5", delete=False) as temp:
        temporary = temp.name
    try:
        with h5py.File(temporary, "w") as file:
            file.attrs["photfdtd_format_version"] = _FORMAT_VERSION
            _CheckpointWriter(file, grid._grid).dump(grid)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_grid(folder):
    """Load relocated runs and restore saved tensors on the active torch device."""
    folder = os.fspath(folder)
    with h5py.File(os.path.join(folder, "saved_grid.h5"), "r") as file:
        version = file.attrs.get("photfdtd_format_version", 1)
        if version not in (1, _FORMAT_VERSION):
            raise ValueError(f"Unsupported photfdtd checkpoint version {version}")
        grid = _CheckpointReader(file).load()
        if version == 1:
            for name in ("E", "H", "inverse_permittivity"):
                if name in file:
                    setattr(grid._grid, name, file[name][...])
    grid.folder = grid._grid.folder = folder
    for detector in grid._grid.detectors:
        for name in ("E", "H"):
            if hasattr(detector, name) and getattr(detector, name) is None:
                setattr(detector, name, [])
        if hasattr(detector, "_target"):
            detector._target = os.path.join(folder, str(detector.name))
    return grid
