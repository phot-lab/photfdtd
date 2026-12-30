"""Independent Maxwell checks. Do not reuse philsol's derivative matrices."""
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from photfdtd import philsol
from photfdtd.solve import Solve


def model(axis, loss=0.):
    # An unequal grid, anisotropic core and oblique offsets expose all permutations.
    n = np.full((34, 27, 3), 1.444, dtype=complex if loss else float)
    normal = 'xyz'.index(axis)
    axes = [i for i in range(3) if i != normal] + [normal]
    n[9:21, 8:20, axes] = np.array([3.48, 3.42, 3.45]) + (1j * loss if loss else 0)
    spacing = [40e-9, 20e-9]
    spacing.insert(normal, 10e-9)
    grid = SimpleNamespace(inverse_permittivity=np.expand_dims(n**-2, normal),
                           background_index=1.444, grid_spacing_x=spacing[0],
                           grid_spacing_y=spacing[1], grid_spacing_z=spacing[2])
    solver = Solve(SimpleNamespace(_grid=grid, folder='.'), axis=axis, index=0)
    return solver.calculate_mode(neff=2.45, neigs=2), n


def curl(field, beta, normal, forward):
    def derivative(i, vector):
        if i == normal:
            return 1j * beta * vector
        a = i - int(i > normal)
        side = {'append': 0} if forward else {'prepend': 0}
        return np.diff(vector, axis=a, **side) / (0.04, 0.02)[a]
    out = np.empty_like(field, dtype=complex)
    for i in range(3):
        u, v = (i+1) % 3, (i+2) % 3
        out[..., i] = derivative(u, field[..., v]) - derivative(v, field[..., u])
    return out


class Maxwell(unittest.TestCase):
    def test_global_xyz(self):
        previous = None
        k = 2 * np.pi / 1.55
        for axis in 'xyz':
            data, n = model(axis)
            normal = 'xyz'.index(axis)
            self.assertEqual(len(data['effective_index']), 2)
            if previous is not None:
                np.testing.assert_allclose(np.sort_complex(data['effective_index']), previous, atol=1e-10)
            previous = np.sort_complex(data['effective_index'])
            for i, index in enumerate(data['effective_index']):
                e, h = (np.stack([data[key+a][i] for a in 'xyz'], axis=-1) for key in 'EH')
                flux = np.cross(e, h.conj()).real.sum(axis=(0, 1))
                self.assertGreater(flux[normal], 0.)
                np.testing.assert_allclose(np.delete(flux, normal), 0., atol=1e-9)
                for lhs, rhs in ((curl(e, index*k, normal, True), 1j*k*h),
                                 (curl(h, index*k, normal, False), -1j*k*n**2*e)):
                    self.assertLess(np.linalg.norm(lhs-rhs)/np.linalg.norm(rhs), 1e-8)

    def test_loss_precision_and_first_mode(self):
        data, _ = model('y', 1e-4)
        self.assertGreater(np.max(np.imag(data['effective_index'])), 1e-5)
        n = np.array([1.444, 1.4441, 3.476])
        np.testing.assert_allclose(Solve._indices(n**-2), n, atol=1e-12)
        with tempfile.TemporaryDirectory() as folder:
            Solve.save_mode(folder, data, index=0)
            output = Solve.read_mode(folder)
            for key in ('Ex', 'Hy', 'effective_index'):
                np.testing.assert_allclose(output[key], np.asarray(data[key])[:1])

    def test_periodic_fourier_spectrum(self):
        # All discrete Fourier modes, including a collapsed transverse axis.
        k, dx, dy = 2*np.pi/1.55, .11, .15
        walls = {a+"_boundary_"+d: "periodic" for a in "xy" for d in ("low","high")}
        for nx, ny in ((5,4), (1,12)):
            matrix, _ = philsol.eigen_build(k, np.full((nx,ny,3), 1.7), dx, dy, **walls)
            x2 = (2*np.sin(np.arange(nx)*np.pi/nx)/dx)**2
            y2 = (2*np.sin(np.arange(ny)*np.pi/ny)/dy)**2
            exact = (k*1.7)**2-x2[:,None]-y2
            np.testing.assert_allclose(np.linalg.eigvalsh(matrix.toarray()),
                                       np.sort(np.repeat(exact.ravel(), 2)), atol=1e-10)

    def test_periodic_and_stretch(self):
        n = np.full((11, 9, 3), 1.44)
        k = 2*np.pi/1.55
        with self.assertRaises(ValueError):
            philsol.eigen_build(k, n, .03, .05, x_boundary_high='periodic')
        _, matrices = philsol.eigen_build(k, n, .03, .05, x_boundary_low='periodic',
                                         x_boundary_high='periodic')
        self.assertEqual(matrices['ux'][10, 11], 0.)
        self.assertAlmostEqual(matrices['ux'][10, 0], 1/.03)
        self.assertTrue(np.all(philsol.core.calculate_s(np.array([.04, .08]), k, 1.444).imag > 0))

