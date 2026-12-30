"""SI and normalized magnetic fields, scalar array propagation and spectroscopy."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.constants import physical_constants

from photfdtd.awg_python_main.awg import AWG, Field, Spectrum, Simulate, SimulationOptions, Analyse
from photfdtd.awg_python_main.awg.core import slabindex, diffract, overlap
from photfdtd.intercore_coupling import IntercoreCoupling
from photfdtd.overlap_calculator import OverlapCalculator


class Integrals(unittest.TestCase):
    def test_uniform_coupling(self):
        n, dn2, wavelength = 1.45, 1e-5, 1.55e-6
        z0 = physical_constants['characteristic impedance of vacuum'][0]
        omap = np.full((2, 3, 1, 3), np.sqrt(n**2+dn2))
        for units, record, h in [('auto', {}, n/z0), ('scaled', {}, n),
                                  ('auto', {'effective_index': [n]}, n)]:
            coupling = IntercoreCoupling(20e-9, record, record, wavelength, 0, omap,
                                         n, 0, 1, magnetic_units=units)
            a = np.ones((2, 3))
            kappa = coupling.calculate_intercore_coupling(a,0,0,h*a,0,0, 2*a,0,0,2*h*a,0,0)
            self.assertAlmostEqual(kappa, np.pi*dn2/(wavelength*n), places=8)
        for i, normal in enumerate('xyz'):
            u, v = 'xyz'[(i+1)%3], 'xyz'[(i+2)%3]
            fields = {'axis': normal, 'E'+u: [1.], 'E'+v: [0.], 'H'+u: [0.], 'H'+v: [n]}
            self.assertAlmostEqual(OverlapCalculator(1., fields, fields, 1).overlap[0,0], 1., places=14)

    def test_phasors_and_power(self):
        x, y = np.linspace(-1, 1, 31), np.linspace(-1.5, 1.5, 37)
        u = np.full((len(y), len(x)), 1j)
        f = Field((x,y), u, 2*u)
        self.assertAlmostEqual(f.power(), 6.)
        self.assertAlmostEqual(f.normalize().power(), 1.)
        self.assertAlmostEqual(overlap(x, x, -3j*x), 1.)
        with self.assertRaises(ValueError):
            overlap(x, 0*x, x)

    def test_slab_and_line_diffraction(self):
        # Symmetric TE0 dispersion, independent even-mode equation.
        n = slabindex(1.55, .22, 1.44, 3.48, 1.44)[0]
        k = 2*np.pi/1.55
        h = k*np.sqrt(3.48**2-n**2)
        self.assertAlmostEqual(h*np.tan(.11*h), k*np.sqrt(n**2-1.44**2), places=10)
        x = np.linspace(-30, 30, 1601)
        u = np.exp(-(x/5)**2)
        for method in ('rs','fr'):
            out, _ = diffract(1.55,1.44,u,x,0.,120.,method)
            scaled, _ = diffract(1550,1.44,u,1000*x,[0.],120000.,method)
            np.testing.assert_allclose(out, scaled, atol=1e-11)
            z = 120.
            expected = np.exp(-1j*k*1.44*z)/np.sqrt(1-2j*z/(k*1.44*5**2))
            self.assertLess(abs(out[0]-expected), 1e-3)

    def test_single_device_spectrum(self):
        model = AWG(N=8, No=3, do=1.4, L0=1.e4, core=3.48, clad=1.44, subs=1.44)
        original = model.dl
        model.dl = original*1.01
        self.assertAlmostEqual(model.dl, original*1.01)
        opts = SimulationOptions(PhaseErrorVariance=.02, PropagationLoss=3.)
        spec = Spectrum(model, .001, 8, model.d, model.do, model.m,
                        Points=241, Samples=3, Options=opts)
        for w, t in zip(spec.wavelength, spec.transmission):
            result = Simulate(model, w, Options=opts, Points=241, PhaseErrors=spec.phase_errors)
            self.assertEqual(result.arrayField.x.size, 241)
            np.testing.assert_allclose(t, result.transmission)
            self.assertGreater(t.sum(), 0.)
            self.assertLessEqual(t.sum(), 10**(-.3)+1e-4)

    def test_si_wrapper_preserves_dispersion(self):
        from tempfile import TemporaryDirectory
        from photfdtd.awg_python_main.awg import AWG_Simulation
        def core(w):
            return 3.48 - .1*(w-1.55)
        with TemporaryDirectory() as folder:
            device = AWG_Simulation(1.44, core, 1.44, 1550e-9, 2e-9, 1, 3,
                                    450e-9, 220e-9, 8, 100e-6, 1.5e-6,
                                    50e-6, 800e-9, 10e-6, "DEMUX", 1, "z",
                                    FSR=40e-9, foldername=folder)
            self.assertAlmostEqual(device.model.L0, 50.)
            self.assertAlmostEqual(device.model.core.index(1.54), core(1.54))
            self.assertGreater(device.group_index, device.model.nc)
            self.assertAlmostEqual(device.model.dl*device.model.nc, device.m*1.55)

    def test_distribution_uses_one_physical_device(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from photfdtd.awg_python_main.awg import Distribution, Material, dispersion
        for count in (3,4):
            model = AWG(No=count, Ni=1)
            with TemporaryDirectory() as folder, patch.object(Distribution, "plot_field"), \
                    patch("photfdtd.awg_python_main.awg.distribution.Simulate") as solver:
                instance = Distribution(model, folder, "default", Options=SimulationOptions(PhaseErrorVariance=.2))
                self.assertEqual(solver.call_count, count)
                self.assertAlmostEqual(np.mean(instance.wavelengths), model.lambda_c)
                self.assertAlmostEqual(model.channel_spacing, .0004)
                for call in solver.call_args_list:
                    self.assertEqual(call.kwargs["Points"], 250)
                    np.testing.assert_array_equal(call.kwargs["PhaseErrors"], instance.phase_errors)
                fixed = Distribution(model, folder, "same", points=171)
                self.assertEqual(fixed.wavelengths, [model.lambda_c]*count)
                self.assertEqual(solver.call_args.kwargs["Points"], 171)
            self.assertGreater(model.getArrayAperture().index(1.55)[0], 1.44)
        n, _ = dispersion(Material(1.44), 1.54, 1.56, point=3)
        np.testing.assert_allclose(n, 1.44)
        n, _ = dispersion(lambda w: [2.,1.6] if w < 1.55 else [2.], 1.54,1.56,point=3)
        self.assertTrue(np.isnan(n[1,2]))

    def test_central_input_is_symmetric_at_design_wavelength(self):
        # An odd number of points places a quadrature node exactly on
        # the shared edge of the middle pair in an even-sized array.
        model = AWG(N=8, No=3, do=1.4)
        for mode in ("rect", "solve", "gaussian"):
            result = Simulate(model, model.lambda_c, Points=151,
                              Options=SimulationOptions(ModeType=mode))
            for field in (result.inputField, result.slabField,
                          result.arrayField, result.outputField):
                np.testing.assert_allclose(field.Ex, field.Ex[::-1], atol=1e-10)
            self.assertAlmostEqual(result.transmission[0], result.transmission[-1], places=10)

    def test_wrong_wavelength_crosstalk(self):
        w = 1.55+np.arange(-50,51)*.0001
        db = np.stack([-v-3*((w-1.55+.002*(1-i))/.00055)**2
                       for i,v in enumerate([1,2,4])], axis=1)
        db[50,0] = -12
        report = Analyse(SimpleNamespace(wavelength=w, transmission=10**(db/10)), 1.55, .002)
        self.assertAlmostEqual(report.IL, 4.)
        self.assertAlmostEqual(report.AX, 10.)
        self.assertTrue(np.isnan(report.NXs[1]))
        np.testing.assert_allclose(report.BW3s, 1.1, atol=.005)

