"""Power normalization, periodic layers and independent FDTD vs matrix validation."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from photfdtd.gui import examples, optics, plots, worker
from photfdtd.gui.project import validate, save
from photfdtd.gui.remesh import remesh


class OpticalTests(unittest.TestCase):
    def test_physical_layer_geometry(self):
        from photfdtd.gui.devices import mask_for
        for kind, n, first, second in (("tff",1,28,24), ("grating",7,18,27)):
            c = validate(examples.example(kind))["config"]
            self.assertEqual(c["sources"][0]["waveform"],"gaussian")
            tags = mask_for(c["objects"][0])
            pair = [1]*first + [2 if kind == "tff" else 0]*second
            np.testing.assert_array_equal(tags[:,0,0], pair*n)
            self.assertTrue(np.all(tags == tags[:,:1]))
            self.assertEqual(len(worker.setup(c).boundaries),3)
            changed = remesh(c, 12.5)["config"]
            self.assertEqual(changed["sources"][0]["size"][1], changed["shape"][1])
            self.assertEqual(remesh(changed,10)["config"]["objects"], c["objects"])

    def test_invalid_normal_incidence(self):
        c = examples.example("tff")
        for path in ("width","source","detector","loss","short"):
            d = deepcopy(c)
            if path == "width":
                d["objects"][0]["size"][1] -= 1
            elif path == "source":
                d["sources"][0]["size"][1] -= 1
            elif path == "detector":
                d["detectors"][0]["position"][0] = 250
            elif path == "loss":
                d["background_k"] = .02
            else:
                d["steps"] = 12
            with self.assertRaises(ValueError):
                validate(d)

    def test_actual_yee_flux_and_exports(self):
        c = examples.example("tff", spacing_nm=25)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            save(path/"config.json",c)
            worker.solve(path)
            raw = path/"result.npz"
            with np.load(raw,allow_pickle=False) as a:
                self.assertTrue(np.allclose(a["E"][:,0], a["E"][:,-1]))
                d = json.loads(str(a["optics"]))
                self.assertEqual(d, json.loads((path/"result.json").read_text(encoding="utf8"))["optics"])
                self.assertEqual(a["sample_Ey_Hz"].shape,(c["steps"],4))
                self.assertGreater(np.linalg.norm(a["reference_Ey_Hz"]),0.)
            self.assertLess(d["max_balance_error"],.005)
            k = d["wavelength_nm"].index(1550)
            self.assertLess(abs(d["R"][k]-d["theory_R"][k]),.001)
            self.assertLess(d["R"][k],.005)
            self.assertAlmostEqual(d["reference_R"][k],.04)
            self.assertIn(b"theory_R",plots.export_data(raw,format="csv",kind="optics"))
            self.assertIn(b"<svg",plots.render_plot(raw,format="svg",kind="optics"))

    def test_single_frequency_and_bragg(self):
        model = examples.example("grating",waveform="continuous")
        idx = np.array([1550.])
        theory, bare = optics.theory(model,idx)
        self.assertGreater(theory[0], .98)
        self.assertEqual(bare[0],0.)
        n, period = 500, 20.3
        h = np.arange(n) * 2*np.pi/period
        fields = np.array([np.cos(h),np.cos(h+np.pi/period)]*2).T
        data = optics.evaluate(model,fields,fields,1550e-9/299792458/period)
        self.assertEqual(data["wavelength_nm"],[1550.])
        self.assertAlmostEqual(data["T"][0],1.)
        self.assertAlmostEqual(data["R"][0],0.)

    def test_focus_axes(self):
        c = examples.example("fwg")
        self.assertEqual(c["sources"][0]["waveform"],"continuous")
        self.assertEqual(c["optical"], "fwg")
        record = optics.evaluate(c, (np.array([1.,3.,1.]),np.array([.2,.3,1.,.3,.2])),
                                 (np.ones(3), np.ones(5)), 1.)
        self.assertEqual(record["peak_nm"],30)
        self.assertAlmostEqual(record["width_nm"],30/.7)
        self.assertIsNone(record["reference_width_nm"])
        lines = plots.export_data({"optics":record},kind="optics",format="csv").splitlines()
        self.assertEqual(len(lines),6)
        self.assertIn(b"transverse_reference",lines[0])


if __name__ == "__main__":
    unittest.main()
