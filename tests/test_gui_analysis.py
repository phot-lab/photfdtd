"""User-defined probes, material layouts and reference invariants."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd.gui import analysis, optics
from photfdtd.gui.examples import example
from photfdtd.gui.project import validate
from photfdtd.gui.remesh import remesh


def custom(kind, preset):
    c = example(preset)
    c.pop("optical", None)
    c["name"] = "Arbitrary project"
    for i, obj in enumerate(c["objects"]):
        obj["name"] = f"Material {i}"
    if kind == "ports":
        c["detectors"].append(analysis.input_probe(c))
    c["analysis"] = analysis.suggest(c, kind)
    return c


class AnalysisTests(unittest.TestCase):
    def test_blank_suggestions(self):
        for mode in ("rt", "focus", "ports"):
            self.assertEqual(analysis.suggest(dict(sources=[]), mode)["kind"], mode)
        self.assertIsNone(analysis.input_probe({}))

    def test_actual_substrate_layers_and_priority(self):
        c = custom("rt", "tff")
        # A full-width semi-infinite glass substrate, overwritten by a
        # quarter-wave coating assembled from two abutting rectangles.
        c["objects"] = [
            dict(type="box", name="A", start=[130, 0, 0], size=[182, 16, 1], n=1.5625),
            dict(type="box", name="B", start=[130, 0, 0], size=[31, 7, 1], n=1.25),
            dict(type="waveguide", name="C", start=[130, 7, 0], size=[31, 9, 1], n=1.25),
        ]
        c["analysis"].update(reference_keep=[0], samples=11, min_nm=1500, max_nm=1600)
        validate(c)
        self.assertEqual(len(analysis.reference(c)["objects"]), 1)
        self.assertEqual(analysis.wavelengths(c).tolist(), list(range(1500, 1601, 10)))
        result, bare = optics.theory(c, np.array([1550.]))
        self.assertLess(result[0], 1.e-28)
        self.assertAlmostEqual(bare[0], ((1.5625-1)/(1.5625+1))**2)
        c["objects"].reverse()
        c["analysis"]["reference_keep"] = [2]
        validate(c)
        np.testing.assert_allclose(optics.theory(c, np.array([1550.]))[0], bare)
        c["objects"].pop()
        c["analysis"]["reference_keep"] = []
        c["objects"][0]["size"][0] -= 1
        with self.assertRaises(ValueError):
            validate(c)

    def test_invalid_references_and_probes(self):
        c = custom("rt", "grating")
        for bad in (dict(reference_keep=[0, 0]), dict(reference_keep=[True]),
                    dict(samples=5), dict(transmission=0), dict(reflection=-1),
                    dict(min_nm=1000, max_nm=1600, samples=400)):
            with self.assertRaises(ValueError):
                validate(dict(c, analysis=dict(c["analysis"], **bad)))
        with self.assertRaises(ValueError):
            validate(dict(c, optical="tff"))
        valid = validate(c)["config"]
        self.assertEqual(valid["analysis"]["kind"], "rt")

    def test_focus_plane_keeps_ey_coordinates(self):
        for c in (example("fwg"), custom("focus", "fwg")):
            if "analysis" in c:
                c["analysis"]["axis_y"] -= 5
            finer = remesh(c, 15)["config"]
            exit_x = sum(finer["objects"][0][key][0] for key in ("start", "size"))
            self.assertEqual((finer["detectors"][0]["position"][0]-exit_x)*15, 1500)
            if "analysis" in c:
                self.assertEqual(finer["analysis"]["exit_x"], exit_x)
                original = remesh(finer, 30)["config"]
                self.assertEqual(c["analysis"], original["analysis"])
                finer["analysis"]["exit_x"] -= 8
                with self.assertRaises(ValueError):
                    validate(finer)

    def test_fix_short_scan_and_retained_input_medium(self):
        c = custom("rt", "tff")
        c["steps"] = 50
        with self.assertRaises(ValueError):
            validate(c)
        c = remesh(c, 10, duration_fs=110.)["config"]
        validate(c)
        c["objects"].append(dict(type="box", name="Incident", start=[0, 0, 0],
                                 size=[130, 16, 1], n=1.15))
        with self.assertRaises(ValueError):
            validate(c)
        c["analysis"]["reference_keep"] = [2]
        validate(c)
        _, bare = optics.theory(c, np.array([1550]))
        self.assertAlmostEqual(bare[0], ((1.15-1.5)/(1.15+1.5))**2)

    def test_mode_windows_and_reverse_drop(self):
        for preset, directions in (("waveguide", [1]), ("ysplitter", [1, 1]),
                                   ("ring", [1, -1])):
            with self.subTest(preset=preset):
                c = custom("ports", preset)
                validate(c)
                self.assertEqual(c["analysis"]["directions"], directions)
                bad = deepcopy(c)
                bad["analysis"]["outputs"] = [0, 0]
                bad["analysis"]["directions"] = [1, 1]
                with self.assertRaises(ValueError):
                    validate(bad)
                c["detectors"][-1]["position"][0] = c["sources"][0]["position"][0]
                with self.assertRaises(ValueError):
                    validate(c)


if __name__ == "__main__":
    unittest.main()
