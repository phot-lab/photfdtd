"""Bounded staging for full-resolution detector histories.

TemporaryFile belongs to the worker's ExitStack. Windows also closes its
delete-on-close handle when the supervisor terminates a cancelled worker.
"""
from math import prod
import tempfile
from zipfile import ZipFile

import numpy as np


CHUNK_BYTES = 1 << 20
STREAM_AT = 32 << 20


class Buffer:
    """A time-major stream, preserving the simulation dtype without conversion."""

    def __init__(self, owner, field, steps, shape, channels=1):
        stack, folder, chunk = owner
        self.file = stack.enter_context(tempfile.TemporaryFile(dir=folder))
        self.dtype = np.dtype(str(field.dtype).split(".")[-1])
        self.steps = steps
        self.shape = tuple(shape)
        self.channels = channels
        self.stride = prod(shape) * self.dtype.itemsize
        self.chunk = min(chunk, steps, max(1, CHUNK_BYTES // self.stride))
        size = (channels, self.chunk, *shape)
        self.data = (np.empty(size, self.dtype) if isinstance(field, np.ndarray)
                     else field.new_empty(size))
        self.written = 0

    def push(self, q, *fields):
        i = q % self.chunk
        for j, values in enumerate(fields):
            self.data[j, i] = values
        if i + 1 == self.chunk or q + 1 == self.steps:
            for j in range(self.channels):
                data = self.data[j, :i+1]
                if not isinstance(data, np.ndarray):
                    data = data.detach().cpu().numpy()
                self.file.seek((j*self.steps+self.written)*self.stride)
                self.file.write(memoryview(data).cast("B"))
            self.written = q + 1
            if self.written == self.steps:
                self.file.flush()
                self.data = None

    def read(self, start, stop, channel=0):
        if not 0 <= start < stop <= self.written:
            raise ValueError("Incomplete probe buffer")
        self.file.seek((channel*self.steps+start)*self.stride)
        data = self.file.read((stop-start)*self.stride)
        return np.frombuffer(data, dtype=self.dtype).reshape(stop-start, *self.shape)

    def blocks(self):
        for start in range(0, self.steps, self.chunk):
            yield start, self.read(start, min(start+self.chunk, self.steps))


class Member:
    """NPY stream. Disk probes use Fortran order to place time last."""

    def __init__(self, buffer, axis=None):
        self.buffer, self.axis = buffer, axis

    def write(self, target):
        b = self.buffer
        is_port = self.axis is None
        shape = ((2, b.steps, *b.shape) if is_port else (*b.shape[:-1], b.steps))
        np.lib.format.write_array_header_1_0(target, dict(
            descr=b.dtype.str, fortran_order=not is_port, shape=shape))
        if is_port:
            b.file.seek(0)
            while data := b.file.read(CHUNK_BYTES):
                target.write(data)
        else:
            for _, block in b.blocks():
                if self.axis == 3:
                    x,y,z = np.moveaxis(block, -1, 0)
                    values = np.hypot(np.hypot(x, y), z)
                else:
                    values = block[..., self.axis]
                target.write(values.transpose(0,3,2,1).tobytes())


class Port(Member):
    """Read exact, bounded subsequences during the two spectral fits."""
    def __init__(self, buffer, start=0, stop=None):
        super().__init__(buffer)
        self.start = start
        self.stop = buffer.steps if stop is None else stop
        self.shape = (2, self.stop-self.start, *buffer.shape)

    def __getitem__(self, key):
        channel, time = key
        a,b,step = time.indices(self.shape[1])
        if step != 1:
            raise ValueError("Only contiguous port windows are supported")
        if channel == slice(None):
            return Port(self.buffer, self.start+a, self.start+b)
        return self.buffer.read(self.start+a, self.start+b, channel)


def save(path, **arrays):
    """Write standard, uncompressed NPZ, also readable by np.load."""
    with ZipFile(path, "w") as archive:
        for name, value in arrays.items():
            with archive.open(name+".npy","w",force_zip64=True) as target:
                if isinstance(value, Member):
                    value.write(target)
                else:
                    np.lib.format.write_array(target, np.asarray(value), allow_pickle=False)
