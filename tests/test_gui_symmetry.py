"""Mirror reduction against a full Yee grid with identical outer faces."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd.gui import project, symmetry, worker
from photfdtd.gui.examples import example
from photfdtd.gui.remesh import remesh


def sample():
    return dict(project.DEFAULT, shape=[28,21,18], steps=50, spacing_nm=50, pml=3,
                background_n=1., objects=[], symmetry={"y":-1,"z":1},
                sources=[dict(type="point",name="S1",position=[9,10,9],
                              wavelength_nm=1550,polarization="y",amplitude=1.,
                              waveform="gaussian")],
                detectors=[dict(type="point",name="far",position=[13,15,12],component="Ey"),
                           dict(type="block",name="span",position=[13,5,5],
                                size=[2,11,9],component="Hz")])


class Mirrors(unittest.TestCase):
    def test_full_coordinates_and_output(self):
        c = sample()
        info = project.validate(c)
        meta = info["symmetry_info"]
        self.assertEqual(meta["shape"],[28,12,10])
        self.assertEqual(meta["full_shape"],c["shape"])
        self.assertEqual(info["output_mib"],project.validate(dict(c,symmetry={}))["output_mib"])
        full = worker.setup(c,full_reference=True)
        self.assertEqual(full.shape,(28,22,19))
        section = (slice(13,15),slice(5,16),slice(5,14))
        local,far = [],[]
        for _ in range(c["steps"]):
            full.step()
            local.append(full.H[section+(2,)].copy())
            far.append(full.E[13,15,12,1])
        self.assertGreater(np.max(np.abs(far)),1.e-7)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            project.save(folder/"config.json",c)
            worker.solve(folder)
            manifest = project.load(folder/"result.json")
            self.assertEqual(manifest["shape"],c["shape"])
            self.assertEqual(manifest["symmetry_info"],meta)
            with np.load(folder/"result.npz",allow_pickle=False) as data:
                self.assertEqual(json.loads(data["config"].item()),c)
                np.testing.assert_allclose(data["traces"][0],far,atol=1.e-12)
                np.testing.assert_allclose(data["probe_1"],np.stack(local,-1),atol=1.e-12)
                for key in ("E","H"):
                    expected = getattr(full,key)[:28,:21,:18]
                    self.assertEqual(data[key].shape,(28,21,18,3))
                    np.testing.assert_allclose(data[key],expected,atol=1.e-12)

    def test_plane_and_line_parity(self):
        # Rotate the same 2D problem through all three mirror normals.
        for a in range(3):
            for sign,n in ((1,20),(-1,21)):
                b,t = (a+1)%3,(a+2)%3
                c = sample()
                c.update(shape=[1,1,1],detectors=[],symmetry={"xyz"[a]:sign})
                c["shape"][a],c["shape"][b] = n,22
                s = c["sources"][0]
                s.update(type="line",position=[0,0,0],size=[1,1,1],profile="gaussian",
                         polarization="xyz"[a if sign<0 else t])
                s["position"][a],s["position"][b],s["size"][a] = 6,8,9
                c = project.validate(c)["config"]
                half,whole = worker.setup(c),worker.setup(c,full_reference=True)
                for _ in range(45):
                    half.step()
                    whole.step()
                for f in ("E","H"):
                    np.testing.assert_allclose(symmetry.full_field(half,f),
                                               symmetry.full_field(whole,f),atol=1.e-12)

    def test_invalid_symmetry(self):
        c = sample()
        cases = [dict(symmetry=bad) for bad in (None,1,[],{"xy":1},{"x":True},{"z":0},{"z":-1})]
        cases.extend([dict(background_k=.02),dict(capture={"kind":"ports"}),
                      dict(sources=[dict(c["sources"][0],position=[9,11,9])]),
                      dict(detectors=[dict(type="current",name="I",position=[4,4,4])])])
        for options in cases:
            with self.subTest(options=options),self.assertRaises(ValueError):
                project.validate(dict(c,**options))
        obj = dict(name="cover",type="box",start=[1,0,0],size=[2,8,18],n=1.5)
        c.update(yee_average=True,objects=[obj])
        with self.assertRaisesRegex(ValueError,"Asymmetric"):
            project.validate(c)
        # A later object of background material restores physical symmetry.
        c["objects"].append(dict(obj,n=1.))
        self.assertIn("symmetry_info",project.validate(c))

    def test_vector_port_full_aperture(self):
        c = sample()
        c.update(shape=[44,25,20],spacing_nm=75,yee_average=True,
                 objects=[dict(name="core",type="waveguide",n=2.5,
                               start=[0,9,8],size=[44,7,4])])
        c["sources"][0].update(type="plane",profile="mode",position=[9,4,4],
                               size=[1,17,12],wavelength_nm=1200)
        half,whole = worker.setup(c),worker.setup(c,full_reference=True)
        for _ in range(45):
            half.step()
            whole.step()
        self.assertGreater(abs(whole.E).max(),1.e-3)
        for key in ("E","H"):
            np.testing.assert_allclose(symmetry.full_field(half,key),
                                       symmetry.full_field(whole,key),atol=1.e-10)

    def test_remesh_and_preservation(self):
        for c,dx in ((sample(),35),(dict(project.DEFAULT,yee_average=True,
                                       symmetry={"y":-1,"z":1}),30),
                     (dict(example("ysplitter"),symmetry={"y":-1}),15)):
            old = deepcopy(c)
            info = remesh(c,dx)
            self.assertEqual(info["config"]["symmetry"],c["symmetry"])
            self.assertEqual(c,old)
            back = remesh(info["config"],c["spacing_nm"])["config"]
            back.pop("_physical")
            self.assertEqual(back,old)
        self.assertNotIn("symmetry_info",project.validate(project.DEFAULT))

    def test_centered_line_at_high_pml(self):
        c = sample()
        c.update(shape=[42,40,1],pml=6,spacing_nm=40,detectors=[],symmetry={"y":1})
        c["sources"][0].update(type="line",profile="plane",size=[1,27,1],
                               position=[9,7,0],polarization="z")
        for dx in (20,10):
            fine = remesh(c,dx)["config"]
            s = fine["sources"][0]
            self.assertEqual((s["position"][1]+s["size"][1]-1)*dx,1320)
            self.assertEqual(2*s["position"][1]+s["size"][1],fine["shape"][1]+1)
            back = remesh(fine,40)["config"]
            back.pop("_physical")
            self.assertEqual(back,c)


if __name__=="__main__":
    unittest.main()
