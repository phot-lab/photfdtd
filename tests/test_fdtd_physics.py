"""Independent physical checks of the public Yee stepping API."""
import math
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd import fdtd as fd
from photfdtd.fdtd._symmetry import MirrorDomain
from photfdtd.fdtd.waveforms import hanning, pulse_oscillation


def section(axis, value):
    return tuple(value if i == axis else slice(None) for i in range(3))


def host(value):
    return value if isinstance(value, np.ndarray) else value.detach().cpu().numpy()


class Physics(unittest.TestCase):
    def setUp(self):
        fd.set_backend("numpy")
        self.addCleanup(fd.set_backend, "numpy")

    def test_courant_limits_and_nonuniform_axes(self):
        for invalid in (0., -0.1, float("nan"), 1.001):
            with self.assertRaises(ValueError):
                fd.Grid((4, 1, 1), courant_number=invalid)
        for shape, c, eps in (((33, 1, 1), 1., 1.), ((33, 1, 1), .5, .25),
                              ((33, 17, 1), 2**-.5, 1.)):
            with self.assertRaisesRegex(ValueError, "CFL"):
                fd.Grid(shape, courant_number=c, permittivity=eps)
        fd.Grid((33, 1, 1), courant_number=1., permittivity=2.)
        with self.assertRaisesRegex(ValueError, "CFL"):
            fd.Grid((64, 1, 1), permittivity=.5)
        with self.assertRaisesRegex(ValueError, "CFL"):
            fd.Grid((64, 1, 1))[1:3, :, :] = fd.Object([1., .3, 2.])
        for eps, number in ((.5, .5), (1., .9999)):
            grid = fd.Grid((64, 1, 1), grid_spacing=25e-9, permittivity=eps, courant_number=number)
            self.assertAlmostEqual(fd.c * grid.time_step / grid.grid_spacing, number)
            grid.E[32, 0, 0, 1] = 1
            grid.run(128, progress_bar=False)
            self.assertLess(np.max(abs(grid.E)), 2)
        grid = fd.Grid((9, 9, 1), grid_spacing_x=33e-9, grid_spacing_y=25e-9, courant_number=.5)
        self.assertAlmostEqual(fd.c*grid.time_step*np.hypot(1/33e-9, 1/25e-9), .5*np.sqrt(2))

    def test_discrete_energy_and_periodic_seam(self):
        for edge in ("periodic", "pec", "bare"):
            g = fd.Grid((12, 10, 9), grid_spacing_x=23e-9, grid_spacing_y=41e-9, grid_spacing_z=16e-9)
            rng = np.random.default_rng(24)
            g.E[:] = rng.standard_normal(g.E.shape)
            g.H[:] = rng.standard_normal(g.H.shape)
            e = h = (...,)
            if edge == "periodic":
                for a in range(3):
                    g[section(a, 0)] = fd.PeriodicBoundary()
                    g.E[section(a, 0)] = g.E[section(a, -1)]
                    g.H[section(a, -1)] = g.H[section(a, 0)]
                e, h = (slice(1, None),)*3, (slice(None, -1),)*3
            if edge == "pec":
                g._symmetry = MirrorDomain(g.shape, {}, "xyz")
                g._symmetry.apply(g.E, True)
                g._symmetry.apply(g.H, False)
            energy = []
            for _ in range(100):
                old = g.E[e].copy()
                g.update_E()
                energy.append((old*g.E[e]).sum() + (g.H[h]**2).sum())
                g.update_H()
            self.assertLess(np.ptp(energy)/energy[0], 1e-13)
        g = fd.Grid((20, 1, 1))
        g[0, :, :] = fd.PeriodicBoundary()
        g[0, 0, 0] = fd.PointSource(phase_shift=math.pi/2, real_EH_unit=False)
        g.step()
        self.assertEqual(g.E[0, 0, 0, 2], 1.)
        np.testing.assert_array_equal(g.E[0], g.E[-1])
        g = fd.Grid((17, 9, 1), grid_spacing_y=5e-9)
        self.assertEqual(g._handle_distance(-15e-9, "y"), -3)
        g[0, :, :] = fd.PeriodicBoundary()
        g[[0, 16], [3, 6], [0, 0]] = fd.LineSource(
            phase_shift=math.pi/2, real_EH_unit=False, waveform="plane")
        g.step()
        np.testing.assert_array_equal(g.E[0, [3, 6], 0, 2], [1., 1.])

    def test_low_loss_discrete_energy_balance(self):
        rng = np.random.default_rng(762918)
        shape = (13, 9, 7)
        eps, mu = rng.uniform(1.1, 3.6, (2, *shape, 3))
        sigma = np.array([6., 12., 24.])
        g = fd.Grid(shape, grid_spacing_x=60e-9, grid_spacing_y=30e-9,
                    grid_spacing_z=125e-9, permeability=mu)
        g[:, :, :] = fd.AbsorbingObject(eps, sigma)
        g.E[:], g.H[:] = rng.normal(size=(2, *shape, 3))
        energy, dissipated = [], []
        for _ in range(50):
            e, h = g.E.copy(), g.H.copy()
            g.step()
            energy.append(np.sum(eps*g.E**2 + mu*h*g.H))
            dissipated.append(np.sum(sigma*g.time_step/(2*fd.eps0)*(g.E+e)**2))
        self.assertLess(energy[-1], energy[0])
        np.testing.assert_allclose(energy[1:] + np.cumsum(dissipated[1:]), energy[0],
                                   rtol=2e-13, atol=0)

    def test_pml_echo_and_reset(self):
        g = fd.Grid((400, 1, 1), permittivity=3.48**2, grid_spacing=40e-9)
        with self.assertRaisesRegex(ValueError, "two"):
            g[:1, :, :] = fd.PML()
        g[:12, :, :] = fd.PML()
        g[-12:, :, :] = fd.PML()
        q = np.arange(math.ceil(440*3.48/.99))*.99/3.48
        signal = []
        for t in q - 65:
            g.step()
            g.E[200, 0, 0, 1] += math.exp(-.5*(t/12)**2)*math.cos(2*math.pi*t/28)
            signal.append(abs(g.E[280, 0, 0, 1]))
        signal = np.asarray(signal)
        self.assertLess(signal[q > 300].max()/signal[q < 210].max(), 1e-4)
        g.reset()
        g.step()
        self.assertFalse(g.E.any() or g.H.any())

    def test_matched_initial_constraints(self):
        from photfdtd.fdtd.boundaries import DomainBorderPML
        for shape in ((22, 1, 1), (13, 14, 1), (13, 14, 15)):
            grid = fd.Grid(shape)
            DomainBorderPML(grid, 3)
            self.assertEqual(len(grid.boundaries), 2 * grid.D)
            for axis, n in enumerate(shape):
                if n == 1:
                    continue
                for field in (grid.E, grid.H):
                    for component in range(3):
                        high = (axis == component) == (field is grid.E)
                        field[section(axis, -1 if high else 0) + (component,)] = 1
            grid.run(3, progress_bar=False)
            self.assertFalse(grid.E.any() or grid.H.any())

    def test_invalid_media_and_boundaries_leave_no_state(self):
        grid = fd.Grid((17, 9, 1))
        grid[:3, :, :] = fd.PML()
        for wall, key in ((fd.PML(name="bad"), slice(None, 4)),
                          (fd.PeriodicBoundary(name="bad"), 0)):
            with self.assertRaises(AttributeError):
                grid[key, :, :] = wall
            self.assertIsNone(wall.grid)
            self.assertFalse(hasattr(grid, "bad"))
            self.assertEqual(len(grid.boundaries), 1)
        for obj in (fd.Object(np.ones((5, 4, 2)), name="bad"),
                    fd.AbsorbingObject(4., np.ones((5, 4, 2)), name="bad"),
                    fd.Object(4., priority_matrix=np.nan, name="bad")):
            with self.assertRaises(ValueError):
                grid[3:7, 2:4, :] = obj
            self.assertFalse(grid.objects or grid._losses or grid.priority.any())
            self.assertFalse(hasattr(grid, "bad"))
        grid[-1, :, :] = fd.Object(4.)
        self.assertTrue((grid.inverse_permittivity[-1] == .25).all())
        grid.step()

    def test_high_level_overlap_and_removal(self):
        import photfdtd
        backends = ["numpy"]
        if os.getenv("PHOTFDTD_TEST_CUDA") == "1":
            backends += ["torch.float64", "torch.cuda.float32"]
        for backend in backends:
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as folder:
                fd.set_backend(backend)
                sim = photfdtd.Grid(16, 9, 1, permittivity=2., permeability=2., folder=folder)
                guide = photfdtd.Waveguide(11, 5, 1, 3, 4, 0, name="first", refractive_index=2.,
                                           priority=2, grid=sim)
                cap = photfdtd.Waveguide(9, 5, 1, 8, 4, 0, name="second", refractive_index=3.,
                                         priority=4, grid=sim)
                sim.add_object(guide)
                self.assertEqual(guide.x, -2)
                sim.add_object(cap)
                sim.del_object(cap)
                self.assertFalse(hasattr(sim._grid, "second"))
                material = host(sim._grid.inverse_permittivity)
                self.assertTrue((material[:9, 4] == .25).all())
                self.assertTrue((material[9:, 4] == .5).all())
                sim.add_object(cap)
                sim.del_object(guide)
                self.assertTrue((host(sim._grid.priority)[4:13, 4] == 4.).all())
                sim.del_object(cap)
                self.assertTrue((host(sim._grid.inverse_permittivity) == .5).all())
                self.assertFalse(sim._grid.objects)

    def test_plane_material_order_and_reset(self):
        fields = []
        for order in ("first", "last", "reset"):
            grid = fd.Grid((32, 7, 6))
            grid[:, 0, :] = fd.PeriodicBoundary()
            grid[:, :, 0] = fd.PeriodicBoundary()
            if order == "first":
                grid[:, :, :] = fd.Object(4.)
            grid[7, :, :] = fd.PlaneSource(period=25, waveform="plane", polarization="y",
                                            phase_shift=1.3, real_EH_unit=False)
            if order == "last":
                grid[:, :, :] = fd.Object(4.)
            elif order == "reset":
                grid.run(10, progress_bar=False)
                grid.reset()
                grid.inverse_permittivity[:] = .25
            grid.run(20, progress_bar=False)
            fields.append(np.stack((grid.E, grid.H)))
        for other in fields[1:]:
            np.testing.assert_array_equal(fields[0], other)

    def test_legacy_checkpoint(self):
        with self.assertRaises(TypeError):
            fd.Grid((24, 1, 1), pml_model="legacy")
        g = fd.Grid((24, 1, 1), permittivity=2.25)
        with self.assertRaises(AttributeError):
            g.pml_model = "legacy"
        g[-6:, :, :] = fd.PML()
        g.H[17, 0, 0, 2] = 1.
        state = dict(g.__dict__)
        state.pop("_matched_pml")
        state.pop("_open_axes")
        state["boundaries"][0]._cE[0] = -.1
        for model in ({}, {"_pml_model": "legacy"}, {"pml_model":"legacy"}):
            restored = fd.Grid.__new__(fd.Grid)
            with self.assertWarnsRegex(RuntimeWarning, "read-only"):
                restored.__setstate__(dict(state, **model))
            self.assertAlmostEqual(restored.boundaries[0]._cE[0], -.1)
            for method in (restored.reset, restored.step, restored.update_E,
                           restored.update_H, lambda: restored.run(1, progress_bar=False)):
                with self.assertRaisesRegex(RuntimeError, "read-only"):
                    method()
            self.assertEqual(restored.H[17, 0, 0, 2], 1.)
        fresh = fd.Grid((21, 1, 1))
        fresh[:3, :, :] = fd.PML()
        fresh.E[3, 0, 0, 1] = 1.
        fresh.step()
        # A checkpoint written with the previously explicit matched model
        # is compatible, as is a checkpoint written without a selector now.
        current = pickle.loads(pickle.dumps(fresh))
        del fresh._matched_pml
        fresh._pml_model = "matched"
        saved = pickle.loads(pickle.dumps(fresh))
        for grid in current, saved:
            grid.run(7, progress_bar=False)
        np.testing.assert_array_equal(saved.E, current.E)
        np.testing.assert_array_equal(saved.H, current.H)

    def test_diagonal_loss_and_priority(self):
        backends = ["numpy.float64", "numpy.float32"]
        if os.getenv("PHOTFDTD_TEST_CUDA") == "1":
            backends += ["torch.float64", "torch.cuda.float64", "torch.cuda.float32"]
        for backend in backends:
            with self.subTest(backend=backend), patch.dict(os.environ, PHOTFDTD_CUDA_SLAB="3"):
                fd.set_backend(backend)
                g = fd.Grid((15, 8, 9), grid_spacing=100e-9)
                for a in range(3):
                    g[section(a, 0)] = fd.PeriodicBoundary()
                eps = np.array([2., 3., 4.])
                sigma = np.array([0., 5.e4, 1.e5])
                g[:, :, :] = fd.AbsorbingObject(eps, sigma, priority_matrix=10)
                g[3:10, :, :] = fd.Object(9., priority_matrix=3)
                g[5:8, :, :] = fd.Object(5., priority_matrix=10)
                g[6:7, :, :] = fd.Object(4., priority_matrix=11)
                self.assertEqual(float(g.priority[5, 0, 0]), 10.)
                self.assertEqual(float(g.priority[6, 0, 0]), 11.)
                g.E[:] = 1.
                g.step()
                s = g.time_step * sigma / (2*fd.eps0*eps)
                np.testing.assert_allclose(host(g.E)[5, 2, 3], (1-s)/(1+s), atol=2e-7)
                np.testing.assert_array_equal(host(g.E)[6, 2, 3], np.ones(3))
        with self.assertRaisesRegex(ValueError, "Complex"):
            fd.Object(3+1j)

    def test_source_registration_is_atomic(self):
        grid = fd.Grid((18, 12, 8))
        for source, region in (
            (fd.PointSource(name="S"), (slice(1, 3), 2, 2)),
            (fd.PointSource(name="S"), (18, 3, 2)),
            (fd.LineSource(name="S", waveform="gaussian"), ([2, 2], [3, 3], [1, 1])),
            (fd.SoftArbitraryPointSource(np.ones(3), name="S"), (-19, 3, 2)),
            (fd.LineSource(name="S"), (slice(1, 2), 2, 2)),
            (fd.PlaneSource(name="S", polarization="y"), (0, slice(None), slice(None))),
            (fd.SoftArbitraryPointSource(np.ones(3), name="S"), (slice(1, 3), 2, 2)),
        ):
            with self.assertRaises(ValueError):
                grid[region] = source
            self.assertIsNone(source.grid)
            self.assertFalse(grid.sources or grid.detectors or hasattr(grid, "S"))
        grid[3, 4, 5] = source
        self.assertIs(source, grid.S)
        self.assertIs(source.current_detector, grid.S_I)
        with self.assertRaises(ValueError):
            grid[2, 2, 2] = fd.PointSource(name="S")
        self.assertEqual(grid.sources, [source])
        grid.step()

    def test_source_units_and_fwhm(self):
        g = fd.Grid((11, 9, 7), grid_spacing=11e-9, grid_spacing_z=24e-9)
        src = fd.SoftArbitraryPointSource(np.array([1.]), real_EH_unit=True)
        g[5, 4, 3] = src
        g.run(1, progress_bar=False)
        self.assertAlmostEqual(g.E[5, 4, 3, 2]*24e-9/math.sqrt(fd.eps0), 1.)
        g.reset()
        self.assertFalse(src.current_detector.I or src.source_voltage)
        g[1, 2, 3] = fd.PointSource(period=15, pulse_type="gaussian")
        self.assertAlmostEqual(g.sources[-1].frequency * g.time_step * 15, 1.)
        self.assertAlmostEqual(pulse_oscillation(.5, .5, 1., 0.)**2, .5)
        self.assertAlmostEqual(pulse_oscillation(.5, 0., 1., 0., math.pi/2), 1.)
        self.assertAlmostEqual(hanning(1., 1.5, 3, math.pi/2), -1.)
        self.assertEqual(hanning(1., 3., 3), 0.)

    def test_mirrored_scalar_medium(self):
        for n in (24, 25):
            fields = []
            for signs in ({}, {"x": 1}):
                domain = MirrorDomain((n, 19, 1), signs, "x")
                g = fd.Grid(domain.shape)
                g._symmetry = domain
                media = np.ones((n, 19, 1, 3))
                media[7:-7] = .25
                g.inverse_permittivity[:] = media[:g.Nx]
                g.E[5, 9, 0, 1] = 1.
                if not signs:
                    g.E[n-6, 9, 0, 1] = 1.
                g.run(40, progress_bar=False)
                fields.append(domain.full_field(g.E, True))
            np.testing.assert_array_equal(*fields)


if __name__ == "__main__":
    unittest.main()
