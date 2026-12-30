"""Optical-layout contracts for complete, independently loadable projects."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd.gui import devices, examples
from photfdtd.gui.project import validate


class WorkbenchExamples(unittest.TestCase):
    def test_all_projects_are_standalone(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "library.zip"
            self.assertEqual(examples.export_projects(output), len(examples.QUALIFIED))
            with ZipFile(output) as bundle:
                self.assertEqual(set(bundle.namelist()), {kind + ".json" for kind in examples.QUALIFIED})
            all_output = Path(root) / "experimental.zip"
            examples.export_projects(all_output, include_experimental=True)
            with ZipFile(all_output) as bundle:
                extra = {"experimental_awg_input", "experimental_awg_output"} | examples.CONTROLS
                self.assertEqual(set(bundle.namelist()),
                                 {kind + ".json" for kind in examples.QUALIFIED | extra})
                for kind in examples.QUALIFIED:
                    with self.subTest(kind=kind):
                        item = json.loads(bundle.read(kind + ".json"))
                        self.assertEqual(item, validate(examples.example(kind))["config"])
                        self.assertEqual(item["objects"][0]["type"], kind)
                        self.assertNotIn("pml_model", item)
                        self.assertEqual(item["schema_version"], 2)
                        self.assertTrue(item["sources"] and item["detectors"])
                        obj = item["objects"][0]
                        self.assertEqual(devices.preview(obj)["shape"], obj["size"])
            with self.assertRaises(FileExistsError):
                examples.export_projects(output)

    def test_controls_and_experimental_stars(self):
        self.assertTrue({"phc_waveguide", "hexagonal_pc", "hc_arf", "awg_input",
                         "awg_output"}.isdisjoint(examples.QUALIFIED))
        d, c = (validate(examples.control(key))["config"] for key in ("phc_w1", "phc_w0"))
        for field in ("shape", "spacing_nm", "steps", "sources", "detectors", "pml"):
            self.assertEqual(d[field], c[field])
        w1, w0 = (devices.mask_for(item["objects"][0]) for item in (d, c))
        mid = w1.shape[1]//2
        self.assertTrue(w1[:, mid, 0].all())
        self.assertFalse(w0[:, mid, 0].all())
        np.testing.assert_array_equal(w1, w1[:, ::-1])
        i, j, k = np.nonzero(w1 != w0)
        self.assertLess(np.max(np.abs(j-mid)), 5)
        for kind in ("awg_input", "awg_output"):
            project = validate(examples.star_experiment(kind))["config"]
            body, *ports = project["objects"]
            tags = devices.mask_for(body)[:, :, 0]
            np.testing.assert_array_equal(tags, tags[:, ::-1])
            for side in (0, -1):
                cut = np.zeros(tags.shape[1], dtype=np.uint8)
                for port in ports:
                    if (side == 0) == (port["start"][0] == 0):
                        a = port["start"][1]-body["start"][1]
                        cut[a:a+port["size"][1]] = 1
                np.testing.assert_array_equal(tags[side], cut)

    def test_hollow_walls_and_modal_rejection(self):
        from scipy.ndimage import label

        model = examples.example("hc_arf")
        obj = model["objects"][0]
        for count in range(4, 9):
            obj["params"] = {"count": count}
            glass = devices.mask_for(obj)[0] > 0
            self.assertEqual(label(glass)[1], 1)
            self.assertEqual(label(~glass)[1], count+2)
        model["sources"][0]["profile"] = "mode"
        with self.assertRaisesRegex(ValueError, "leaky-mode"):
            validate(model)

    def test_ports_are_exactly_connected(self):
        kinds = ["sbend", "ysplitter", "taper", "mmi", "arc", "directional_coupler",
                 "mzi", "ring", "awg_input", "awg_output"]
        for kind in kinds:
            for dx in ((30, 15) if kind in examples._DESIGN else (30,)):
                with self.subTest(kind=kind, dx=dx):
                    cfg = validate(examples.example(kind, spacing_nm=dx))["config"]
                    body, *leads = cfg["objects"]
                    tags = devices.mask_for(body)[:, :, 0]
                    x, y, _ = body["start"]
                    left = np.zeros(tags.shape[1], dtype=np.uint8)
                    right = np.zeros_like(left)
                    bottom = np.zeros(tags.shape[0], dtype=np.uint8)
                    for lead in leads:
                        a, b, _ = lead["start"]
                        w, h, _ = lead["size"]
                        if lead["name"] == "Phase section":
                            self.assertEqual(kind, "mzi")
                            self.assertTrue(tags[a-x:a-x+w, b-y:b-y+h].all())
                            continue
                        if a == 0:
                            self.assertEqual(w, x)
                            left[b-y:b-y+h] = 1
                        elif b == 0:
                            self.assertEqual(h, y)
                            bottom[a-x:a-x+w] = 1
                        else:
                            self.assertEqual(a, x + tags.shape[0])
                            right[b-y:b-y+h] = 1
                    np.testing.assert_array_equal(left, tags[0])
                    if kind == "arc":
                        np.testing.assert_array_equal(bottom, tags[:, 0])
                    else:
                        np.testing.assert_array_equal(right, tags[-1])
                    if kind in ("ysplitter", "mmi"):
                        np.testing.assert_array_equal(tags, tags[:, ::-1])

    def test_centered_input_and_output_faces(self):
        for kind in ("circle", "cone", "fiber", "ellipsoid"):
            with self.subTest(kind=kind):
                cfg = examples.example(kind)
                obj = cfg["objects"][0]
                tags = devices.mask_for(obj)
                self.assertTrue(cfg["yee_average"])
                for item in (cfg["sources"][0], cfg["detectors"][0]):
                    x = item["position"][0] - obj["start"][0]
                    np.testing.assert_array_equal(tags[x-1], tags[x])
                    np.testing.assert_array_equal(tags[x+1], tags[x])
                    np.testing.assert_array_equal(tags[x], tags[x, ::-1])
                    np.testing.assert_array_equal(tags[x], tags[x, :, ::-1])
                if kind == "cone":
                    self.assertLess(np.count_nonzero(tags[-1]), np.count_nonzero(tags[0]))
                    obj["params"]["tail_cells"] = obj["size"][0]
                    with self.assertRaisesRegex(ValueError, "shorter"):
                        devices.mask_for(obj)

    def test_lantern_contraction(self):
        from scipy.ndimage import label

        for n in (3, 6):
            kind = f"lantern_{n}mode"
            cfg = examples.example(kind)
            tags = devices.mask_for(cfg["objects"][0])
            self.assertGreater(np.count_nonzero(tags[0]), np.count_nonzero(tags[-1]))
            self.assertEqual(label(tags[0] == 1)[1], n)
            self.assertEqual(label(tags[-1] == 1)[1], n)
            np.testing.assert_array_equal(tags[0], tags[1])
            np.testing.assert_array_equal(tags[-1], tags[-2])
            long = validate(examples.example(kind, length_nm=60000))["config"]
            self.assertEqual(long["shape"][0] * long["spacing_nm"], 60000)


if __name__ == "__main__":
    unittest.main()
