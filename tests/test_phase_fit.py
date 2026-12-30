"""Numerical material coefficients, archive identity, CFL and legacy compatibility."""
from copy import deepcopy
import math
import unittest
import numpy as np

from photfdtd.gui import project,materials,worker


class PhaseFit(unittest.TestCase):
    def config(self):
        return dict(name="test",shape=[26,20,1],pml=3,spacing_nm=40,steps=100,phase_fit=True,
                    backend="numpy",background_n=1.,sources=[dict(type="point",name="S",
                    position=[5,5,0],polarization="z",amplitude=1.,waveform="gaussian",wavelength_nm=1550.)],
                    objects=[dict(name="core",type="box",n=2.,start=[8,5,0],size=[5,5,1])],detectors=[])

    def test_grid_dispersion_and_archive(self):
        c=self.config()
        original=deepcopy(c)
        info=project.validate(c)
        self.assertEqual(c,original)
        self.assertEqual(info["config"]["objects"][0]["n"],2.)
        grid=worker.setup(c)
        h,dt=40e-9,grid.time_step
        S=299792458*dt/h
        for n,pos in [(1.,(4,4,0)),(2.,(10,7,0))]:
            eps=1/np.asarray(grid.inverse_permittivity_region(pos))
            exact=(S*math.sin(math.pi*n*h/1550e-9)/math.sin(math.pi*299792458*dt/1550e-9))**2
            np.testing.assert_allclose(eps,exact,rtol=1e-12)
        for other in (dict(c,phase_fit=False),{k:v for k,v in c.items() if k!="phase_fit"}):
            self.assertNotIn("phase_fit",project.validate(other))
            g=worker.setup(other)
            np.testing.assert_equal(1/g.inverse_permittivity_region((10,7,0)),4.)

    def test_3d_conformal_and_secondary_index(self):
        c=self.config()
        c["shape"][2]=16
        c["sources"][0]["position"][2]=8
        c["objects"][0]["size"][2]=16
        c["conformal"]=True
        g=worker.setup(c)
        numerical,info=materials.phase_materials(c)
        self.assertGreater(info["min_fitted_index"],.99)
        np.testing.assert_allclose(1/g.inverse_permittivity_region((10,7,8)),
                                   numerical["objects"][0]["n"]**2)
        for _ in range(40):
            g.step()
        self.assertTrue(np.all(np.isfinite(g.E)))
        self.assertGreater(np.max(abs(g.E)),0)
        # Native two-material templates can omit n2 and use their legacy default.
        c["objects"]=[dict(c["objects"][0],type="fiber")]
        secondary,_=materials.phase_materials(c)
        self.assertGreater(secondary["objects"][0]["n2"],1.44)
        self.assertLess(secondary["objects"][0]["n2"],1.46)

    def test_invalid_media_and_cfl(self):
        c=self.config()
        for update in [dict(phase_fit="yes"),dict(background_k=.1,background_n=1.5),
                       dict(spacing_nm=190,objects=[]),dict(spacing_nm=200,background_n=3.),
                       dict(mesh_regions=[dict(axis="x",start_nm=240,end_nm=400,spacing_nm=20)])]:
            with self.subTest(update=update),self.assertRaises(ValueError):
                project.validate(dict(c,**update))
        c["sources"].append(dict(c["sources"][0],name="S2",position=[6,6,0],wavelength_nm=1600.))
        with self.assertRaisesRegex(ValueError,"carrier"):
            project.validate(c)
