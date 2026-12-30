"""Physical targets, exact port joins and safe failures on mesh changes."""
from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import sys
import unittest

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd.gui import devices
from photfdtd.gui.examples import example
from photfdtd.gui.project import DEFAULT, dumps, validate
from photfdtd.gui.remesh import remesh, report


def restored(c):
    return {k: v for k, v in c.items() if k != "_physical"}


class PhysicalMesh(unittest.TestCase):
    def test_y_splitter_exact_double_resolution(self):
        old = example("ysplitter")
        checked = deepcopy(old)
        result = remesh(old, 15)
        self.assertEqual(old, checked)
        new, summary = result["config"], result["report"]
        self.assertEqual(new["shape"], [740, 418, 1])
        self.assertEqual(summary["shape_nm"], [11100, 6270, 0])
        self.assertEqual(summary["actual_shape_nm"], summary["shape_nm"])
        self.assertEqual((new["pml"], new["steps"]), (24, 4830))
        self.assertAlmostEqual(summary["pml_nm"], 360.)
        dt = .99*15/(299.792458*np.sqrt(2))
        self.assertAlmostEqual(summary["dt_fs"], dt)
        self.assertAlmostEqual(summary["duration_fs"], 4830*dt)
        self.assertAlmostEqual(summary["last_e_fs"], 4829*dt)
        self.assertAlmostEqual(summary["last_h_fs"], 4829.5*dt)
        body = new["objects"][0]
        self.assertEqual(body["params"]["port_cells"], 30)
        self.assertEqual(body["params"]["flare_cells"], 34)
        tags = devices.mask_for(body)
        np.testing.assert_array_equal(tags, tags[:, ::-1])
        self.assertEqual(tags[0].sum(), 30)
        self.assertEqual(tags[-1].sum(), 60)
        for item in new["sources"] + new["detectors"]:
            self.assertEqual(item["size"][0::2], [1, 1])
        self.assertEqual(new["sources"][0]["size"][1], 194)
        self.assertAlmostEqual(summary["max_error_nm"], 7.5)
        self.assertEqual(restored(remesh(new, 30)["config"]), old)

    def test_centered_input_and_splitter_after_nonintegral_change(self):
        c = remesh(example("ysplitter"), 23)["config"]
        for item, key in ((c["objects"][0], "start"), (c["sources"][0], "position")):
            self.assertEqual(2*item[key][1]+item["size"][1], c["shape"][1])

    def test_legacy_continuous_wave_and_physical_period(self):
        from photfdtd.gui.worker import setup
        for kind, size in (("point", None), ("line", [1, 10, 1]), ("plane", [1, 10, 8])):
            source = dict(name="S1", type=kind, position=[7, 6, 5], polarization="y",
                          wavelength_nm=1550, amplitude=1., waveform="continuous")
            if size:
                source["size"] = size
            c = dict(DEFAULT, backend="numpy", shape=[18, 22, 18], spacing_nm=30,
                     steps=200, pml=2, objects=[], sources=[source], detectors=[])
            before = setup(c)
            self.assertAlmostEqual(before.sources[0].period*before.time_step*299792458.e9, 1550)
            self.assertIn("legacy", report(c)["notes"][-1]["en"])
            for dx in (15, 20, 30):
                result = remesh(c, dx)
                c = result["config"]
                grid = setup(c)
                self.assertAlmostEqual(grid.sources[0].period*grid.time_step*299792458.e9, 1550)
                self.assertIn("legacy", result["report"]["notes"][-1]["en"])

    def test_coarsening_must_not_fuse_strips(self):
        c = example("waveguide")
        c["objects"] = [dict(name="strip"+str(i), type="waveguide",
                             start=[0, y, 0], size=[100, 9, 1], n=2.8)
                        for i, y in enumerate((70, 80))]
        with self.assertRaisesRegex(ValueError, "gap"):
            remesh(c, 60)

    def test_3d_pml_face_and_nonintegral_spacing(self):
        reference = deepcopy(DEFAULT)
        c = remesh(reference, 25)["config"]
        self.assertEqual(c["shape"], [205, 115, 64])
        self.assertEqual(c["pml"], 10)
        src = c["sources"][0]
        self.assertEqual(src["position"][1:], [10, 10])
        self.assertEqual(src["size"], [1, 95, 44])
        self.assertEqual(report(c)["pml_nm"], 240.)
        self.assertEqual(report(c)["actual_pml_nm"], 250.)
        for spacing in (33.7, 29, 35, 25, 40):
            c = remesh(json.loads(dumps(c)), spacing)["config"]
        self.assertEqual(restored(c), reference)

    def test_user_edit_updates_only_changed_targets(self):
        c = remesh(example("waveguide"), 23, pml_nm=365.7, duration_fs=205.3)["config"]
        old = deepcopy(c)
        c["sources"][0]["position"][0] += 2
        b = remesh(c, 17)
        self.assertEqual(b["report"]["shape_nm"], [8400, 5430, 0])
        self.assertEqual(b["report"]["duration_fs"], 205.3)
        self.assertEqual(b["report"]["pml_nm"], 365.7)
        self.assertLessEqual(abs(b["report"]["actual_duration_fs"]-205.3), .5*b["report"]["dt_fs"])
        want = (c["sources"][0]["position"][0]+.5)*23
        got = (b["config"]["sources"][0]["position"][0]+.5)*17
        self.assertLessEqual(abs(got-want), 8.5)
        self.assertEqual(restored(remesh(b["config"], 23)["config"]), restored(c))
        self.assertNotEqual(c, old)

    def test_axes_and_soft_waveform(self):
        for order in permutations(range(3)):
            def rotate(v):
                return [v[i] for i in order]
            source = dict(name="V", type="soft", position=rotate([7, 8, 0]),
                          wavelength_nm=1550, amplitude=1, samples=[0., 1., 0.],
                          waveform="continuous", polarization="z")
            probe = dict(name="Probe", type="current", component="I", position=rotate([21, 20, 0]))
            c = dict(DEFAULT, shape=rotate([40, 36, 1]), spacing_nm=40, steps=16,
                     sources=[source], detectors=[probe], pml=4, objects=[])
            refined = remesh(c, 20)["config"]
            self.assertEqual(refined["shape"], rotate([80, 72, 1]))
            self.assertEqual(refined["sources"][0]["position"], rotate([15, 17, 0]))
            np.testing.assert_allclose(refined["sources"][0]["samples"], [0, .5, 1, .5, 0, 0])
            self.assertEqual(restored(remesh(refined, 40)["config"]), c)

    def test_preserve_dimensionless_and_scaled_values(self):
        c = example("fwg")
        new = remesh(c, 15)["config"]
        for key in ("focal_cells", "wavelength_cells"):
            self.assertAlmostEqual(new["objects"][0]["params"][key], 2*c["objects"][0]["params"][key])
        c = example("mmi")
        for dx in (25, 20, 15, 30):
            continued = remesh(c, dx)["config"]
            obj = continued["objects"][0]
            self.assertEqual(obj["params"]["outputs"], 2)
            np.testing.assert_array_equal(devices.mask_for(obj), devices.mask_for(obj)[:, ::-1])
            self.assertEqual(restored(remesh(continued, 30)["config"]), c)

    def test_infeasible_keeps_original_intact(self):
        for params in (dict(spacing_nm=1), dict(spacing_nm=1000), dict(spacing_nm=40, pml_nm=300),
                       dict(spacing_nm=40, pml_nm=.1), dict(spacing_nm=40, duration_fs=.01),
                       dict(spacing_nm=float("nan"))):
            old = deepcopy(DEFAULT)
            with self.assertRaises(ValueError):
                remesh(old, **params)
            self.assertEqual(DEFAULT, old)
        model = remesh(DEFAULT, 40)["config"]
        model["_physical"]["fields"]["domain0"] = [float("nan"), 1.]
        with self.assertRaises(ValueError):
            validate(model)


if __name__ == "__main__":
    unittest.main()

