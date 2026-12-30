"""Material streaming, Yee energy, and shared-table edge cases."""

import unittest

import numpy as np

from photfdtd import fdtd as fd
from photfdtd.fdtd import _materials
from photfdtd.fdtd._interface import load_coupled


def slabs(values, axis):
    n = values.shape[axis]
    for lo, hi in ((n // 2, n), (0, n // 2)):
        part = tuple(slice(lo, hi) if i == axis else slice(None) for i in range(3))
        yield part, values[part]


class DiagonalMaterials(unittest.TestCase):
    def setUp(self):
        fd.set_backend("numpy")
        self.addCleanup(fd.set_backend, "numpy")

    def test_discrete_energy_and_cross_axis_assembly(self):
        shape = (15, 12, 9)
        rng = np.random.default_rng(121)
        eps = 1 + 11 * rng.random((*shape, 3))
        seed = rng.normal(size=(2, *shape, 3))
        for backend, dtype, tol in (("numpy", np.float64, 1e-13),
                                    ("numpy.float32", np.float32, 2e-6)):
            fd.set_backend(backend)
            reference = None
            for axis in range(3):
                with self.subTest(backend=backend, axis=axis):
                    g = fd.Grid(shape, grid_spacing_x=27e-9, grid_spacing_y=31e-9,
                                grid_spacing_z=22e-9)
                    dt = g.time_step
                    _materials.load_diagonal(g, slabs(eps, axis))
                    np.testing.assert_array_equal(g.inverse_permittivity, (1/eps).astype(dtype))
                    self.assertEqual(g.time_step, dt)
                    g.E[:], g.H[:] = seed
                    energy = []
                    # Signed, time-staggered invariant, no absorbing walls.
                    for _ in range(60):
                        old_e = g.E.copy()
                        g.update_E()
                        energy.append(np.sum(eps*old_e*g.E) + np.sum(g.H*g.H, dtype=float))
                        g.update_H()
                        g.time_steps_passed += 1
                    self.assertLess(np.ptp(energy)/energy[0], tol)
                    if reference is not None:
                        np.testing.assert_array_equal(g.E, reference[0])
                        np.testing.assert_array_equal(g.H, reference[1])
                    else:
                        reference = g.E.copy(), g.H.copy()

    def test_validation_and_coverage(self):
        shape = (7, 5, 3)
        a = np.ones((*shape, 3))
        part, tail = list(slabs(a, 1))
        for blocks in ([], [part], [part, part, tail],
                       [((slice(-7, 7), slice(None), slice(None)), a)],
                       [((slice(None),)*3, a[..., 0])],
                       [((slice(None),)*3, a.astype(complex))]):
            with self.assertRaises(ValueError):
                _materials.load_diagonal(fd.Grid(shape), blocks)
        for bad in (.85, np.nan, np.inf, -1.):
            a[1, 2, 1, 1] = bad
            with self.assertRaises(ValueError):
                _materials.load_diagonal(fd.Grid(shape), slabs(a, 2))
        g = fd.Grid(shape)
        g.step()
        with self.assertRaises(ValueError):
            _materials.load_diagonal(g, slabs(a, 2))

    def test_table_limit_is_exact(self):
        for dtype in (np.float32, np.float64):
            row = np.ones((65536, 1, 1, 3), dtype=dtype)
            row[:, 0, 0, 1] = np.arange(1, 65537)
            table = {}
            ids = _materials._codes(row, table)
            self.assertEqual(len(table), 65536)
            packed = np.frombuffer(b"".join(table), dtype=dtype).reshape(-1, 3)
            np.testing.assert_array_equal(packed[ids.view(np.uint16)], row)
            self.assertIsNotNone(_materials._codes(row[-1:], table))
            extra = np.nextafter(row[-1:], dtype(0))
            self.assertIsNone(_materials._codes(extra, table))

    def test_coupled_curl_adjoint_and_energy(self):
        # Assemble a dense, independent 2x2-block oracle only for this tiny
        # mesh. Unequal spacings detect a swap of the two curl denominators.
        nx,ny = 7,6
        g = fd.Grid((nx,ny,1), grid_spacing_x=24e-9, grid_spacing_y=31e-9)
        rng = np.random.default_rng(20)
        eps = 1.+3*rng.random(g.E.shape)
        tensors = np.zeros((nx,ny,4))
        tensors[1:5,1:4,:] = [.6,.65,.22,.5]
        tensors[3:6,3:5,:] = [.66,.67,-.18,.6]
        matrix = np.diag(1/eps[:,:,:,:2].ravel())
        for x,y in zip(*np.nonzero(tensors[...,2])):
            c = tensors[x,y,2]
            for i in (x,x+1):
                for j in (y,y+1):
                    k,l = 2*(x*ny+j), 2*(i*ny+y)+1
                    u,v = matrix[k,k],matrix[l,l]
                    limit = min(np.sqrt((u-.25)*(v-.25)),np.sqrt((1-u)*(1-v)))
                    pair = np.copysign(min(abs(c),limit),c)
                    matrix[k,l] += .25*pair
                    matrix[l,k] += .25*pair
        bounds = np.linalg.eigvalsh(matrix)
        self.assertGreaterEqual(bounds.min(), .25)
        self.assertLessEqual(bounds.max(), 1.)
        dielectric = np.linalg.inv(matrix)
        load_coupled(g, eps, tensors, pml=0, minimum=.25)
        g.E[...,:2] = rng.normal(size=(nx,ny,1,2))
        hz = g.H[:,:,0,2]
        hz[:] = rng.normal(size=hz.shape)
        energy = []
        for _ in range(80):
            old = g.E[...,:2].flatten()
            dx = np.diff(hz,axis=1,prepend=0) / g.grid_spacing_y
            dy = -np.diff(hz,axis=0,prepend=0) / g.grid_spacing_x
            delta = fd.c*g.time_step * (matrix @ np.stack((dx,dy),axis=-1).ravel())
            g.update_E()
            new = g.E[...,:2].ravel()
            np.testing.assert_allclose(new,old+delta,atol=3e-14,rtol=3e-14)
            energy.append(old @ dielectric @ new + np.sum(hz*hz))
            g.update_H()
            g.time_steps_passed += 1
        self.assertLess(np.ptp(energy)/energy[0], 1.e-13)


if __name__ == "__main__":
    unittest.main()
