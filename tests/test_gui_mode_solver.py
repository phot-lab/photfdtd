"""Physical and schema checks for local section modes, without time stepping."""
from copy import deepcopy
import math
import unittest

import numpy as np
from scipy.optimize import brentq

from photfdtd.gui import devices, examples, materials, mode_solver, project


def slab(dx=15, axis="x", transverse="y", pol="any", boundary="pec"):
    shape = [1,1,1]
    start = [0,0,0]
    size = [1,1,1]
    normal = "xyz".index(axis)
    t = "xyz".index(transverse)
    shape[normal] = size[normal] = 20
    start[t] = round(1800/dx)
    size[t] = round(450/dx)
    shape[t] = 2*start[t]+size[t]
    obj = dict(start=start, size=size, type="box", n=2.8, name="Slab")
    cfg = dict(shape=shape,spacing_nm=dx,background_n=1.444,objects=[obj])
    params = dict(axis=axis,position=8,start=[0,0],size=shape[:normal]+shape[normal+1:],
                  wavelength_nm=1550,count=6,polarization=pol,boundary=boundary)
    return dict(config=cfg,params=params)


def slab_exact(in_plane):
    # Even modes of a symmetric lossless film. In-plane E => magnetic
    # scalar with the normal derivative weighted by inverse permittivity.
    V = math.pi*450/1550*math.sqrt(2.8**2-1.444**2)
    factor = (2.8/1.444)**2 if in_plane else 1.
    def dispersion(u):
        return u*math.tan(u)-factor*math.sqrt(V**2-u**2)
    root = brentq(dispersion, 0., min(math.pi/2-1e-10,V))
    return math.sqrt(2.8**2-(root*1550/(math.pi*450))**2)


class ModeSolverTests(unittest.TestCase):
    def test_slab_dispersion(self):
        for pol in ("y","z"):
            expected = slab_exact(pol=="y")
            coarse,fine = [mode_solver.solve(slab(dx, pol=pol))["modes"] for dx in (30,10)]
            self.assertLess(abs(fine[0]["neff"]-expected), .002)
            self.assertLess(abs(fine[0]["neff"]-expected),abs(coarse[0]["neff"]-expected))
            self.assertEqual(len(fine),2)
            self.assertGreater(fine[0]["neff"],fine[1]["neff"])
            for mode in fine:
                self.assertEqual(mode["polarization"],pol)
                self.assertAlmostEqual(mode["polarization_fraction"],1.)
                self.assertLess(mode["residual"],1e-8)
                self.assertAlmostEqual(np.max(mode["magnitude"]),1.)
                np.testing.assert_allclose(mode["magnitude"], np.sqrt(sum(
                    np.array(mode["E"+axis])**2 for axis in "xyz")), atol=1e-12)

    def test_axis_order_and_power(self):
        for axis in "xyz":
            for u in "xyz":
                if u == axis:
                    continue
                p = slab(30,axis,u,u,"periodic")
                result = mode_solver.solve(p)
                self.assertEqual(result["axes"][0],u)
                self.assertEqual(result["shape"],[135,1])
                self.assertEqual(result["dimension"],1)
                m = result["modes"][0]
                e,h = [np.stack([np.array(m[key+i])[0] for i in "xyz"],1) for key in "EH"]
                self.assertGreater(np.cross(e,h)[:,"xyz".index(axis)].sum(),0.)
                self.assertLess(abs(m["neff"]-slab_exact(True)),.012)

    def test_cross_section_priority_and_locality(self):
        c = examples.example("sbend")
        obj = c["objects"][0]
        x = obj["start"][0]+obj["size"][0]//2
        lo = obj["start"][1]
        w = obj["size"][1]
        c["objects"].append(dict(name="Overwrite",type="box",start=[x,lo,0],size=[1,w//2,1],n=1.6))
        template = devices.mask_for(obj)[x-obj["start"][0],:,0]
        expected = np.where(template==1,obj["n"],c["background_n"])
        expected[:w//2] = 1.6
        p = dict(axis="x",position=x,start=[lo+2,0],size=[w-5,1],wavelength_nm=1550,count=1,
                 polarization="y",boundary="pec")
        result = mode_solver.preview(dict(config=c,params=p))
        np.testing.assert_array_equal(result["index"][0],expected[2:-3])
        self.assertFalse(result["uniform"])
        np.testing.assert_allclose(result["extent_um"],[(lo+2)*.03,(lo+w-3)*.03,0.,.03])
        self.assertEqual(result["config"]["sources"],[])

    def test_vector_strip_and_material_interpolation(self):
        cfg = deepcopy(project.DEFAULT)
        cfg["sources"] = cfg["detectors"] = []
        p = dict(axis="x",position=16,start=[6,6],size=[60,28],wavelength_nm=1550,count=4,
                 polarization="any",boundary="pec")
        result = mode_solver.solve(dict(config=cfg,params=p))
        self.assertEqual(result["shape"],[60,28])
        self.assertTrue(result["uniform"])
        self.assertAlmostEqual(result["peak_index"],materials.lookup("Si",1550)["n"])
        m = result["modes"][0]
        self.assertGreater(m["neff"],1.444)
        self.assertLess(m["neff"],result["peak_index"])
        self.assertGreater(np.max(np.abs(m["Ex"])),1.e-3)
        self.assertEqual(np.shape(m["Ey"]),(28,60))
        self.assertLess(m["residual"],1.e-8)
        p["wavelength_nm"] = 1500
        result = mode_solver.preview(dict(config=cfg,params=p))
        self.assertAlmostEqual(max(map(max,result["index"])),materials.lookup("Si",1500)["n"])

    def test_square_guide_degenerate_basis(self):
        c = dict(shape=[20,36,36],spacing_nm=40,background_n=1.444,
                 objects=[dict(name="Square",type="box",n=3.48,
                               start=[0,14,14],size=[20,8,8])])
        p = dict(axis="x",position=8,start=[0,0],size=[36,36],wavelength_nm=1550,
                 count=2,polarization="any",boundary="pec")
        first,second = mode_solver.solve(dict(config=c,params=p))["modes"]
        self.assertEqual({first["polarization"],second["polarization"]},{"y","z"})
        self.assertAlmostEqual(first["neff"],second["neff"],places=10)
        np.testing.assert_allclose(first["magnitude"],np.transpose(second["magnitude"]),atol=1e-8)

    def test_reject_unsupported_sections(self):
        base = slab()
        for fields in (dict(position=-1),dict(polarization="x"),dict(count=0),
                       dict(boundary="pml"),dict(size=[2,1]),dict(start=[1,0])):
            with self.assertRaises(ValueError):
                mode_solver.validate(dict(base,params=dict(base["params"],**fields)))
        base["config"]["objects"][0]["k"] = .01
        with self.assertRaisesRegex(ValueError,"lossy"):
            mode_solver.solve(base)
        base["config"]["objects"] = []
        with self.assertRaisesRegex(ValueError,"No guided"):
            mode_solver.solve(base)


if __name__ == "__main__":
    unittest.main()
