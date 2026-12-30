"""Independent Yee-volume checks. No simulation steps or GUI startup."""
from pathlib import Path
import sys
import unittest

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd.gui import conformal, mode_solver, soi, _gds_mesh
from photfdtd.gui._modes import slab_mode


def gds(polygon, *, holes=(), dim=2):
    layer = dict(layer=1, datatype=0, cell="check", polarity="positive", clip=[0,0,1600,1600],
                 dbu_nm=1, spacing_nm=100, origin_nm=[0,0,0], z_nm=225,
                 thickness_nm=350, dimension=dim, wavelength_nm=1550,
                 polygons=[[polygon,*holes]])
    obj = dict(name="Layer", n=2., type="gds", axis="z", gds=layer)
    _gds_mesh.remesh(obj,100)
    return obj


def material(*objects, shape=(16,16,1)):
    c = dict(objects=objects, background_n=1., shape=shape, conformal=True)
    return conformal.section(c,tuple(slice(0,m) for m in shape))


class ConformalDielectrics(unittest.TestCase):
    def test_normal_and_tangent(self):
        obj = gds([[425,0],[1400,0],[1400,1600],[425,1600]])
        a = material(obj)
        # Ex[4] spans x=[4,5] and Ey,Ez[4] span [3.5,4.5].
        np.testing.assert_allclose(a[4,8,0], [1/(.25+.75/4), 1.75, 1.75], atol=1.e-12)
        np.testing.assert_allclose(a[5,8,0], 4, atol=1.e-12)
        np.testing.assert_allclose(a[3,8,0], 1, atol=1.e-12)

    def test_inclined_projection_and_omitted_term(self):
        obj = gds([[0,1250],[1250,0],[1600,0],[1600,1600],[0,1600]])
        a = material(obj)
        # x+y=12.5 bisects both Ex[6,6] and Ey[6,6] dual squares.
        normal = np.array([1.,1.])/np.sqrt(2.)
        inv = np.eye(2)/2.5 + (.625-.4)*np.outer(normal,normal)
        np.testing.assert_allclose(1/a[6,6,0,:2], np.diag(inv), atol=1.e-12)
        self.assertAlmostEqual(inv[0,1],.1125)
        self.assertAlmostEqual(np.linalg.norm((inv-np.diag(np.diag(inv)))@normal)/.625, .18)

    def test_joint_cell_tensor(self):
        for sign in (1.,-1.):
            vertices = ([[0,1300],[1300,0],[1600,0],[1600,1600],[0,1600]] if sign > 0
                        else [[0,0],[1600,0],[1600,1600]])
            c = dict(shape=[16,16,1], objects=[gds(vertices)], background_n=1.,
                     conformal=True, conformal_tensor=True)
            b = conformal.cell_tensors(c)
            np.testing.assert_allclose(b[6,6],[.5125,.5125,sign*.1125,.4],atol=1.e-10)
            np.testing.assert_allclose(b[6:9,5:9],conformal.cell_tensors(
                c,(slice(6,9),slice(5,9),slice(0,1))),atol=1.e-10)
            with self.assertRaisesRegex(ValueError,"off-diagonal"):
                conformal.check_port(c,0,6,1,14)

    def test_extrusion_hole_priority(self):
        obj = gds([[100,100],[1500,100],[1500,1500],[100,1500]],
                  holes=[[[500,500],[500,1000],[1000,1000],[1000,500]]],dim=3)
        a = material(obj,shape=(16,16,8))
        np.testing.assert_allclose(a[3,3,2], [1.75,1.75,1/(.25+.75/4)],atol=1.e-12)
        np.testing.assert_allclose(a[7,7,:],1.,atol=1.e-12)
        np.testing.assert_allclose(a[3,3,4],4.,atol=1.e-12)
        box = dict(type="box",n=1.5,start=[0,0,0],size=[16,16,8])
        np.testing.assert_allclose(material(obj,box,shape=(16,16,8)),2.25,atol=1.e-12)

    def test_cylinder_and_arc_area(self):
        for obj, area in [
            (dict(type="circle",axis="z",n=2.,params=dict(centered=1)),
             np.pi*6**2),
            (dict(type="arc",axis="x",n=2.,params=dict(port_cells=3,angle=90)),
             np.pi*(12**2-9**2)/4),
        ]:
            obj.update(start=[2,2,0],size=[12,12,1])
            a = material(obj)
            # Ez is tangent to every sidewall. The sum is the true filled area.
            measured = np.sum((a[:,:,0,2]-1)/3)
            self.assertAlmostEqual(measured, area, delta=.04)
            self.assertTrue(np.all((a >= 1-1.e-10) & (a <= 4+1.e-10)))

    def test_mode_window_matches_volume(self):
        c = soi.example("soi_rib")
        c["conformal"] = True
        payload = soi.section(c)
        info = mode_solver.validate(payload)
        mode_solver._section(info, solving=True)
        self.assertTrue(info["uniform"])
        p = payload["params"]
        roi = tuple(slice(i,i+k) for i,k in zip(p["start"],p["size"]))
        eps = conformal.section(c,(slice(25,26),*roi))[0]
        for component, coeff in zip([1,2,0],info["_coefficients"]):
            np.testing.assert_allclose(coeff,eps[...,component])

    def test_line_mode_aligned_limit(self):
        e = np.r_[np.full(24,2.),np.full(13,7.),np.full(24,2.)]
        longitudinal = np.r_[e[0],.5*(e[1:]+e[:-1])]
        k = dict(dx=30e-9,dt=7e-17,wavelength=1550e-9,in_plane=True)
        f1,y1 = slab_mode(e,average=True,**k)
        f2,y2 = slab_mode(np.c_[e,longitudinal],**k)
        np.testing.assert_allclose(f1,f2,atol=1.e-12)
        self.assertAlmostEqual(y1,y2)


if __name__ == "__main__":
    unittest.main()
