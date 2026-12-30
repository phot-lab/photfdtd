"""Independent physical constants, signed quadrature and spectral phase checks."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import h5py
import numpy as np

from photfdtd import Grid, fdtd
from photfdtd.analyse import Analyse
from photfdtd.fdtd import constants as k, conversions, visualization
from photfdtd.fdtd.fourier import FrequencyRoutines
from photfdtd.gui import materials, optics, project, worker, recordings
from photfdtd.index import Index


class Quantities(unittest.TestCase):
    def setUp(self):
        fdtd.set_backend("numpy")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_si_units_and_signed_quadrature(self):
        for field in ("E", "H"):
            a = getattr(conversions, f"world{field}_to_sim{field}")(1.)
            self.assertAlmostEqual(getattr(conversions, f"sim{field}_to_world{field}")(a), 1.)
        for n in (17, 34):
            e, h = np.zeros((2, 1, n, 3)), np.zeros((2, 1, n, 3))
            e[..., 1] = h[..., 2] = 1.
            h[1] *= -1
            for units, scale in (("si", 1.), ("simulation", 1/k.c)):
                line = Analyse(e[:,0], h[:,0]*scale, 1/n, units=units)
                np.testing.assert_allclose(line.Power["power_positive_x"], [1., 0.])
                np.testing.assert_allclose(line.Power["power_negative_x"], [0., -1.])
            phasor = Analyse(1j*e[:,0], 1j*h[:,0], 1/n, units="si")
            self.assertAlmostEqual(phasor.Power["power_positive_x"][0], .5)
            plane = Analyse(np.repeat(e[:,:,:,None], 5, axis=3),
                            np.repeat(h[:,:,:,None], 5, axis=3), (.005,1/n,.2), units="si")
            np.testing.assert_allclose(plane.Power["power_negative_x"], [0.,-1.])

    def test_geometry_and_magnetic_step(self):
        g = Grid(64,20,8,grid_spacing=20e-9,grid_spacing_x=100e-9,grid_spacing_y=40e-9,
                 grid_spacing_z=10e-9,folder=str(self.folder/"g"),set_PML=False,subregions=[])
        self.assertEqual(g._calculate_time(),1004)
        g._grid.inverse_permeability[3,4,1,2] = .25
        self.assertEqual(g._calculate_time(),2008)
        sub = g.slice_grid(x_slice=[2,9],y_slice=[2,12],z_slice=[0,3])._grid
        self.assertEqual((sub.grid_spacing_x,sub.grid_spacing_y,sub.grid_spacing_z),
                         (100e-9,40e-9,10e-9))
        self.assertEqual(sub.inverse_permeability[1,2,1,2],.25)
        g.set_detector("blockdetector",axis="z",name="block",x=15,y=10,z=4,xlength=6,ylength=4)
        self.assertEqual(g._grid.block._sample_shape,(6,4,1,3))
        g.set_source(source_type="linesource",wavelength=1550e-9,polarization="y",waveform="plane",
                     name="line",x_start=0,x_end=10,y=8,z=4)
        self.assertEqual(list(g._grid.line.x),list(range(10)))
        d = fdtd.CurrentDetector()
        d.grid = g._grid
        g._grid.H[3,3,2:4,0] = -1
        self.assertAlmostEqual(d.single_point_current(3,3,3)*1e9,100.)
        g._grid.H[3,3,2:4,1] = 1
        self.assertAlmostEqual(d.single_point_current(3,3,3)*1e9,140.)

    def test_frequency_padding_and_half_step(self):
        t = np.arange(64)
        phi = .31
        for dtype in (np.float32,np.float64):
            for offset in (0., .5):
                data = np.cos(2*np.pi*(t+offset)/8 + phi).astype(dtype)
                fr = FrequencyRoutines(SimpleNamespace(time_step=1.),data)
                f,v = fr.FFT(offset_steps=offset,amplitude=True)
                self.assertEqual(len(f),33)
                self.assertAlmostEqual(f[np.argmax(abs(v))],.125)
                self.assertAlmostEqual(abs(v[0]),0.,places=6)
                np.testing.assert_allclose(v[8],np.exp(1j*phi),atol=1e-7)
                f,v = fr.FFT(fft_bin_freq_resolution=1/256,offset_steps=offset,amplitude=True)
                self.assertEqual(len(f),129)
                np.testing.assert_allclose(v[32],np.exp(1j*phi),atol=1e-7)
                self.assertEqual(fr.compute_padding(data,1.,fft_bin_freq_resolution=.25),(0,64.))

    def test_disk_units_and_spectral_flux(self):
        g = Grid(16,9,1,grid_spacing=20e-9,folder=str(self.folder),set_PML=False)
        for x,name in [(3,"one"),(8,"two")]:
            g.set_detector("linedetector",x=x,y=4,z=0,ylength=4,name=name)
        grid = g._grid
        grid.total_time = 64
        for d in grid.detectors:
            d.__init_h5file__()
        # Independent 8-step carrier with detector amplitudes 1 and 1/2.
        for q in range(64):
            for x,d,scale in ((3,grid.one,1.), (8,grid.two,.5)):
                grid.E[x,:,:,1] = np.sqrt(k.eps0)*scale*np.cos(q*np.pi/4)
                grid.H[x,:,:,2] = np.sqrt(k.mu0)*scale*np.cos((q+.5)*np.pi/4)
                d.detect_E()
                d.detect_H()
            grid.time_steps_passed += 1
        with h5py.File(self.folder/"one_H.h5") as h5:
            self.assertEqual(h5["H"].attrs["units"],"A/m")
            self.assertEqual(h5["H"].attrs["offset_steps"],.5)
            self.assertEqual(h5["H"].dtype,grid.H.dtype)
        self.assertEqual(grid.one.flux.shape,(64,1,3))
        self.assertAlmostEqual(grid.one.flux[0,0,0]*1e9,80*np.cos(np.pi/8))
        freq,amp = FrequencyRoutines(grid,grid.one).FFT(component="Hz",amplitude=True)
        np.testing.assert_allclose(amp[8],1.,atol=1e-12)
        wl,ratio = g.calculate_Transmission(save_to_txt=False)
        np.testing.assert_allclose(wl,[k.c*grid.time_step*8])
        np.testing.assert_allclose(ratio,[.25])
        g.save_simulation()
        copy = Grid.read_simulation(str(self.folder))
        np.testing.assert_array_equal(copy._grid.one.real_E(),grid.one.real_E())

    def test_spatially_centered_monitor_and_unnamed_files(self):
        for folder in (None, str(self.folder)):
            g = fdtd.Grid((12,8,1), folder=folder)
            g[3,2:6,0] = fdtd.LineDetector(flux_axis="x")
            g[8,2:6,0] = fdtd.LineDetector(flux_axis="x")
            left, right = g.detectors
            self.assertNotEqual(left.name, right.name)
            g.H[2,:,:,2], g.H[3,:,:,2] = 2., 4.
            g.H[8,:,:,2] = 8.
            saved = g.H.copy()
            for detector in g.detectors:
                detector.detect_H()
            np.testing.assert_allclose(left.real_H()[0,:,2], 3./np.sqrt(k.mu0))
            np.testing.assert_allclose(right.real_H()[0,:,2], 4./np.sqrt(k.mu0))
            np.testing.assert_array_equal(g.H,saved)
            g.reset()
            g.E[3,:,:,1] = 1.
            g.run(total_time=3,progress_bar=False)
            self.assertEqual(len(left.real_E()),3)
            self.assertEqual(len(right.real_H()),3)
            self.assertFalse(np.array_equal(left.real_E(),right.real_E()))

    def test_fields_and_level(self):
        g = fdtd.Grid((8,6,1),permittivity=4.,permeability=3.)
        g.E[...,1] = 1
        g.H[...,2] = 2
        np.testing.assert_allclose(visualization._energy_slice(g,(slice(None),slice(None),0)),8.)
        data = np.zeros((2,2,2,1,3))
        data[1,0,...,2] = 2
        data[1,1,...,2] = 1
        level = visualization.dB_map_2D(data,save=False)
        np.testing.assert_allclose(level[:,0],[0.,-6.020599913])

    def test_materials_and_fwhm(self):
        for row in materials.catalog():
            sample = Index(row["id"])
            for nm in np.linspace(row["min_nm"],row["max_nm"],11):
                expected = materials.lookup(row["id"],float(nm))
                n, extinction = sample.get_refractive_index(nm*1e-9)
                self.assertGreaterEqual(extinction,0)
                np.testing.assert_allclose([n,extinction],[expected["n"],expected["k"]],atol=1e-10)
            with self.assertRaises(ValueError):
                sample.get_refractive_index((row["max_nm"]+1)*1e-9)
        y = np.exp(-np.log(2)*(np.arange(-7,8)/2.)**2)
        self.assertAlmostEqual(optics._fwhm(y),4.)
        self.assertIsNone(optics._fwhm(np.zeros(5)))
        self.assertIsNone(optics._fwhm(np.ones(5)))

    def test_rt_window_and_replay(self):
        c = optics.example("tff",30,waveform="continuous")
        c.pop("optical")
        c.update(backend="numpy",shape=[940,8,1],steps=750,pml=20,background_n=1.,objects=[],
                 analysis={"kind":"rt","reflection":0,"transmission":1})
        c["sources"][0].update(position=[24,0,0],size=[1,8,1])
        for d,x in zip(c["detectors"],[30,910]):
            d["position"]=[x,4,0]
        with self.assertRaisesRegex(ValueError,"transit"):
            project.validate(c)
        c["steps"]=2400
        project.save(self.folder/"config.json", c)
        worker.solve(self.folder)
        data = project.load(self.folder/"result.json")["optics"]
        self.assertTrue(data["stable"])
        self.assertLess(abs(data["T"][0]-1),1e-4)
        self.assertEqual(recordings.recalculate(self.folder/"result.npz",c["analysis"]),data)
