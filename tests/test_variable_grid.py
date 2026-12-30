"""Independent checks for primal/dual metrics and nonuniform monitors."""
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from photfdtd import Grid, Subregion, fdtd as fd
from photfdtd.fdtd.mesh import widths_nm


class VariableYee(unittest.TestCase):
    def setUp(self):
        fd.set_backend("numpy")
        self.addCleanup(fd.set_backend,"numpy")

    def test_mesh_grading_and_locations(self):
        cells = widths_nm((128,20,1),40,[dict(axis="x",start_nm=1330,end_nm=2480,
                                               spacing_nm=10,growth=1.25)],8)
        x = cells[0]
        self.assertAlmostEqual(x.sum(),128*40)
        self.assertLessEqual(np.max(np.maximum(x[:-1]/x[1:],x[1:]/x[:-1])),1.25+1e-12)
        mid = np.cumsum(x)-x*.5
        self.assertTrue((x[(mid>1330)&(mid<2480)]<=10.00000001).all())
        np.testing.assert_array_equal(x[:9],40)
        np.testing.assert_array_equal(x[-9:],40)
        with tempfile.TemporaryDirectory() as tmp:
            high = Grid(128,20,1,grid_spacing=40e-9,set_PML=False,folder=tmp,
                        subregions=[Subregion("x",10e-9,1330e-9,2480e-9)])
            self.assertEqual(high.stored_shape,(len(x),20,1))
            np.testing.assert_allclose(high.coordinates("x","Ex"),mid*1e-9,atol=1e-18)
            np.testing.assert_allclose(high.coordinates("x","Hy"),mid*1e-9,atol=1e-18)
            np.testing.assert_allclose(high.coordinates("x","Ey"),np.r_[0,x.cumsum()[:-1]]*1e-9,atol=1e-18)
            self.assertEqual(high.index_at("x",mid[90]*1.e-9,"Ex"),90)
            high.set_PML(4)
            high._grid.step()

    def test_weighted_energy_and_fallback(self):
        shape = 13,10,7
        rng = np.random.default_rng(325)
        h = tuple(rng.uniform(20e-9,45e-9,n) for n in shape)
        dual = tuple(np.r_[a[0],.5*(a[:-1]+a[1:])] for a in h)
        eps = rng.uniform(1.2,5,(*shape,3))
        mu = rng.uniform(1,2,(*shape,3))
        weights = []
        for electric in (True,False):
            v = np.empty_like(eps)
            for k in range(3):
                x,y,z = [h[a] if (a==k)==electric else dual[a] for a in range(3)]
                v[...,k] = x[:,None,None]*y[None,:,None]*z[None,None,:]
            weights.append(v)
        seed = rng.normal(size=(2,*shape,3))
        compare = []
        for backend in ("0","numpy"):
            with patch.dict("os.environ",PHOTFDTD_CPU=backend):
                grid = fd.Grid(shape,cell_widths=h,permittivity=eps,permeability=mu)
                self.assertAlmostEqual(grid.time_step*fd.c*np.sqrt(sum(a.min()**-2 for a in h)),.99)
                grid.E[:],grid.H[:] = seed
                energy = []
                for k in range(48):
                    old = grid.E.copy()
                    grid.update_E()
                    energy.append(np.sum(weights[0]*eps*old*grid.E+weights[1]*mu*grid.H**2))
                    grid.update_H()
                    grid.time_steps_passed += 1
                self.assertLess(np.ptp(energy)/energy[0],2.e-14)
                compare.append((grid.E.copy(),grid.H.copy()))
        np.testing.assert_allclose(compare[0],compare[1],rtol=1.e-13,atol=1.e-13)

    def test_spacing_and_boundary_guards(self):
        for h in ([1,1],[-1,1,2],[0,1,2],[1,float("inf"),2]):
            with self.assertRaises(ValueError):
                fd.Grid((3,1,1),cell_widths=(h,None,None))
        g = fd.Grid((8,1,1),cell_widths=(np.linspace(2,3,8),None,None))
        with self.assertRaises(ValueError):
            g[:2,:,:] = fd.PML()
        with self.assertRaises(ValueError):
            g[0,:,:] = fd.PeriodicBoundary()
        self.assertEqual(len(g.boundaries),0)

    def test_plane_weights(self):
        x,y,z = [np.arange(n,dtype=float)+3. for n in (8,5,6)]
        g = fd.Grid((8,5,6),cell_widths=(x,y,z))
        g[3,0:4,1:4] = monitor = fd.BlockDetector(flux_axis="x")
        np.testing.assert_array_equal(monitor.sample_areas("x"),(y[:,None]*z[None,1:5])[None,:,:])
        with self.assertRaises(ValueError):
            monitor.sample_area("x")
        g.H[2,...,2] = -x[2]
        g.H[3,...,2] = x[3]
        monitor.detect_H()
        np.testing.assert_allclose(monitor.H[-1][...,2],0.,atol=1.e-14)
