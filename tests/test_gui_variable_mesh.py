"""Physical coordinates, finite-volume coefficients and Yee guide operators."""
from copy import deepcopy
import unittest

import numpy as np

from photfdtd.gui import conformal, mesh, project
from photfdtd.gui._modes import slab_mode
from photfdtd.gui.remesh import remesh
from photfdtd.gui.worker import _Probe


def fixture():
    return dict(name="test",shape=[96,64,1],spacing_nm=40.,pml=5,background_n=1.,
                schema_version=2,steps=1220,backend="numpy",objects=[
                    dict(name="core",type="waveguide",start=[0,26,0],size=[96,12,1],n=2.)],
                sources=[dict(name="source",type="line",profile="mode",direction=1,
                              position=[10,8,0],size=[1,48,1],polarization="y",
                              wavelength_nm=1550.,waveform="continuous",amplitude=1.)],
                detectors=[dict(name="field",position=[82,30,0],component="Ey")])


Y = dict(axis="y",start_nm=947.,end_nm=1613.,spacing_nm=15.,growth=1.3)
X = dict(axis="x",start_nm=1500.,end_nm=2100.,spacing_nm=20.,growth=1.3)


class VariableGrid(unittest.TestCase):
    def test_roundtrip_and_design(self):
        base = fixture()
        before = deepcopy(base)
        trial = remesh(base,40,mesh_regions=[X,Y])
        self.assertEqual(base,before)
        refined = trial["config"]
        view = trial["mesh"]
        self.assertEqual(refined["shape"],base["shape"])
        self.assertEqual(refined["objects"],base["objects"])
        self.assertEqual(view["shape"],[len(v)-1 for v in view["edges_nm"]])
        self.assertGreater(view["shape"][1],64)
        i = view["detectors"][0]["position"][0]
        self.assertAlmostEqual(view["edges_nm"][0][i],82*40)
        self.assertLessEqual(abs(trial["report"]["actual_duration_fs"]-
                                 trial["report"]["duration_fs"]),.501*view["dt_fs"])
        clear = remesh(refined,40,mesh_regions=[])["config"]
        for k,v in base.items():
            self.assertEqual(clear[k],v)

    def test_material_volume_and_dual_flux(self):
        c = fixture()
        c["mesh_regions"] = [X,Y]
        c,_ = mesh.map_config(c)
        eps = conformal.section(c,tuple(slice(0,n) for n in c["shape"]))
        faces = np.array(c["_mesh_edges_nm"][1])
        mids = .5*(faces[1:]+faces[:-1])
        dual = np.r_[2*faces[0]-mids[0],mids]
        for i,coords in ((1,faces),(0,dual),(2,dual)):
            coverage = np.diff(np.clip(coords,26*40,38*40))/np.diff(coords)
            theory = 1/(1-.75*coverage) if i==1 else 1+3*coverage
            np.testing.assert_allclose(eps[:,:,0,i],np.broadcast_to(theory,eps.shape[:2]),atol=1.e-10)

    def test_weighted_slab_equations(self):
        h = np.r_[np.ones(18),np.full(34,.55),np.ones(21)]
        dual = np.r_[h[0],.5*(h[:-1]+h[1:])]
        ep = np.ones(len(h))*1.44**2
        ep[25:47] = 2.9**2
        elong = np.r_[ep[0],.5*(ep[1:]+ep[:-1])]
        dx,dt,wl = 40.e-9,5.e-17,1550.e-9
        k = (2*dx/(299792458.*dt))*np.sin(np.pi*299792458.*dt/wl)
        for in_plane in (False,True):
            profile,_,b = slab_mode(np.c_[ep,elong] if in_plane else ep,dx,dt,wl,
                                    widths=h,return_b=True,in_plane=in_plane)
            if in_plane:
                H = profile*ep
                flux = np.diff(np.r_[0,H,0]) / np.r_[dual*elong,h[-1]*ep[-1]]
                residual = np.diff(flux)/h+k*k*H-b*b*profile
            else:
                flux = np.diff(np.r_[0,profile,0])/np.r_[h[0],h]
                residual = np.diff(flux)/dual+(k*k*ep-b*b)*profile
            self.assertLess(np.max(abs(residual)),1.e-11)

    def test_weighted_probe(self):
        class Grid:
            E = np.zeros((4,1,1,3))
            H = E.copy()
            cell_widths = (np.array([1.,2.,3.,1.]),np.ones(1),np.ones(1))
            _gui_mesh_config = {}
        g = Grid()
        g.E[2,0,0,1] = 2.
        item = dict(type="line",position=[0,0,0],size=[4,1,1],component="Ey")
        det = _Probe(g,item,1)
        det.sample(0)
        out = np.zeros((8,1))
        det.finish(0,out,{})
        self.assertAlmostEqual(out[1,0],6/7)
        self.assertAlmostEqual(out[6,0],6/7)

    def test_rejections(self):
        for fields in (dict(mesh_regions=[dict(X,axis="z")]),dict(_mesh_edges_nm=[]),
                       dict(mesh_regions=[dict(X,start_nm=360)]),
                       dict(mesh_regions=[Y],conformal=True,conformal_tensor=True)):
            with self.subTest(fields=fields),self.assertRaises(ValueError):
                project.validate(dict(fixture(),**fields))
