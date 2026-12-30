"""Independent checks for strided power monitors and discrete optical cutoffs."""
import json
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from photfdtd import Grid, fdtd
from photfdtd.fdtd.fourier import FrequencyRoutines
from photfdtd.gui import analysis, examples, optics, project, recordings


class Sampling(unittest.TestCase):
    def setUp(self):
        fdtd.set_backend("numpy")

    def test_monitor_indices_and_signed_spacing(self):
        g = fdtd.Grid((14, 8, 3), grid_spacing_y=2.e-8)
        for key, expected in ((slice(0,8,2), [0,2,4,6]),
                              (slice(None,None,-1), list(range(7,-1,-1))),
                              (slice(-4,None), [4,5,6,7]),
                              (slice(-1,1,-2), [7,5,3])):
            g[4,key,1] = fdtd.LineDetector()
            line = g.detectors[-1]
            self.assertEqual(line.y, expected)
            self.assertEqual(line.sample_spacing, abs(expected[1]-expected[0])*2.e-8)
        g[6, 7:1:-2, 1] = fdtd.BlockDetector()
        self.assertEqual(g.detectors[-1].y,[7,5,3,1])
        g[7, 7:1:-2, 1] = fdtd.CurrentDetector()
        self.assertEqual(g.detectors[-1].y,[7,5,3,1])
        n = len(g.detectors)
        with self.assertRaises(ValueError):
            g[0, 3, 1] = fdtd.CurrentDetector(name="invalid")
        self.assertFalse(hasattr(g,"invalid"))
        self.assertEqual(len(g.detectors), n)

    def test_equal_area_power_across_strides(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Grid(15,8,8,grid_spacing=1.e-7,folder=folder,set_PML=False)
            grid = model._grid
            grid[3,:,:] = fdtd.BlockDetector(name="input_plane",flux_axis="x")
            grid[9,::2,::2] = fdtd.BlockDetector(name="sparse_plane",flux_axis="x")
            grid[10,[0,2,2,6],:] = fdtd.BlockDetector(name="duplicate",flux_axis="x")
            for q in range(64):
                grid.E[...,1] = np.sin(q*np.pi/8)
                grid.H[...,2] = np.sin((q+.5)*np.pi/8)
                for d in grid.detectors:
                    d.detect_E()
                    d.detect_H()
            a,b = grid.detectors[:2]
            self.assertEqual(a.sample_area("x")*4,b.sample_area("x"))
            wl, ratio = model.calculate_Transmission("input_plane","sparse_plane", save_to_txt=False)
            np.testing.assert_allclose(ratio,[1.])
            with self.assertRaisesRegex(ValueError,"uniform"):
                model.calculate_Transmission("input_plane","duplicate", save_to_txt=False)

    def test_off_grid_frequency_limits(self):
        fft = FrequencyRoutines(SimpleNamespace(time_step=1.),np.ones(4))
        for wanted in (2,4,8):
            f, a = fft.FFT((.02,.13),wanted)
            self.assertGreaterEqual(len(f),wanted)
            self.assertTrue(np.all((f >= .02) & (f <= .13)))
            np.testing.assert_allclose(a, np.exp(-2j*np.pi*f[:,None]*np.arange(4)).sum(axis=1))

    @staticmethod
    def film(n, wl, dx=100):
        c = optics.example("tff",dx,waveform="continuous")
        del c["optical"]
        c.update(shape=[140,8,1],steps=2400,pml=20,background_n=n,objects=[],
                 analysis={"kind":"rt","reflection":0,"transmission":1})
        c["sources"][0].update(position=[24,0,0],size=[1,8,1],wavelength_nm=wl)
        for x,d in zip((30,100),c["detectors"]):
            d["position"]=[x,4,0]
        return c

    def test_yee_axial_propagation_cutoff(self):
        for n in (1.,1.5,3.48):
            s = .99/np.sqrt(2.)
            threshold = float(np.pi*s*100/np.arcsin(s/n))
            for factor in (.999999,1.):
                with self.assertRaisesRegex(ValueError,"cutoff"):
                    project.validate(self.film(n,threshold*factor))
            with self.assertRaisesRegex(ValueError,"transit"):
                project.validate(self.film(n,threshold*1.000001))
            project.validate(self.film(n,threshold*4))
        c = self.film(1.,1100.)
        # This layer is hidden by a second one only in the sample.
        c["objects"]=[dict(type="box",name=name,start=[42,0,0],size=[8,8,1],n=n)
                      for name,n in (("hidden",4.),("cover",1.))]
        project.validate(c)
        c["analysis"]["reference_keep"]=[0]
        with self.assertRaisesRegex(ValueError, "cutoff"):
            project.validate(c)

    def test_arrival_precedes_window(self):
        c = self.film(1.,1550.,30.)
        c["shape"][0]=940
        c["detectors"][1]["position"][0]=910
        c["sources"][0]["waveform"]="gaussian"
        c["steps"]=750
        with self.assertRaisesRegex(ValueError,"transit"):
            project.validate(c)
        c["steps"]=2400
        project.validate(c)
        # A pulse needs eight periods after arrival, a CW fit needs twenty.
        # Keep both thresholds covered independently of preset defaults.
        for name, waveform, short in (
            ("fwg", "continuous", 750), ("ysplitter", "continuous", 1478),
            ("waveguide", "continuous", 1478), ("ring", "continuous", 1480),
            ("ring", "gaussian", 1100),
        ):
            c = examples.example(name, capture=True, waveform=waveform)
            project.validate(c)
            with self.assertRaisesRegex(ValueError,"transit"):
                project.validate(dict(c,steps=short))

    def test_reference_scaling_and_clock(self):
        c = self.film(1.5,1800.)
        meta = recordings.describe(c)
        dt = meta["dt_s"]
        q = np.arange(c["steps"]) * (2*np.pi*299792458*dt/1800.e-9)
        field = np.cos(q)
        h = 1.5*np.cos(q+q[1]/2)
        sample = np.column_stack((field,h,field,h))
        for factor in (1.e-17, 1., 1.e8):
            result = optics.evaluate(c, sample*factor, sample*factor, dt)
            np.testing.assert_allclose(result["T"],[1.])
            np.testing.assert_allclose(result["R"],[0.])
            self.assertTrue(result["stable"])
        wrong = dt*2
        archive = dict(config=json.dumps(c), dt_s=wrong,
                       capture=json.dumps(dict(meta,dt_s=wrong)))
        with self.assertRaisesRegex(recordings.MissingData, "time step"):
            recordings.recalculate(archive,c["analysis"])

    def test_focus_requires_an_output_plane(self):
        c = examples.example("fwg")
        c["detectors"][0]["position"][0] = c["sources"][0]["position"][0]
        with self.assertRaises(ValueError):
            project.validate(c)
        c = examples.example("fwg")
        c["objects"][0]["params"]["focal_cells"] = c["shape"][0]
        with self.assertRaises(ValueError):
            project.validate(c)

    def test_weak_spectral_tail_and_incomplete_window(self):
        from unittest.mock import patch
        from photfdtd.gui import ring
        c = self.film(1.,1550.)
        c["sources"][0]["waveform"] = "gaussian"
        field = np.zeros((c["steps"],4))
        field[-1] = 1.
        result = optics.evaluate(c,field,field,1.e-16)
        self.assertFalse(result["stable"])
        self.assertNotIn("max_window_delta",result)
        # Last frequency is in a separate batch. Reject normalization by
        # a vanishingly small incident power even if its own batch is flat.
        def fake(trace, eps, dx, dt, wl, phase, omega, average, widths=None):
            self.assertIsNone(widths)
            return np.where(wl > 1515.5e-9, 1.e-8, 1.), np.zeros(len(wl))
        with patch.object(ring,"_project",fake):
            with self.assertRaisesRegex(ValueError, "Weak incident"):
                ring.analyze([np.zeros((2,15,3))]*2, [np.ones(3)]*2, 30.e-9,
                             1.e-16, np.arange(1500,1517), False, [1])


if __name__ == "__main__":
    unittest.main()
