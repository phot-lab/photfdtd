"""Read-only optical reductions, including archives from before capture plans."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from photfdtd.gui import analysis, examples, recordings
from photfdtd.gui.project import validate


def archive(c):
    plan = recordings.describe(c)
    return dict(config=json.dumps(c), capture=json.dumps(plan), dt_s=plan["dt_s"])


class TestRecording(unittest.TestCase):
    def test_flux_taps_are_live_views(self):
        c = examples.example("tff")
        c["steps"] = 2
        meta = recordings.describe(c)
        shape = (*c["shape"], 3)
        grid = SimpleNamespace(E=np.zeros(shape), H=np.zeros(shape))
        monitor = recordings.Recorder(c, grid, meta)
        for q in range(2):
            grid.E[..., 1] = 10+q
            grid.H[..., 2] = np.arange(shape[0])[:,None,None]+q
            monitor.sample(q)
        actual = monitor.finish("sample")["rt_sample"]
        for j,x in enumerate(meta["planes"]):
            np.testing.assert_array_equal(actual[:,j], [[10,x-.5],[11,x+.5]])

    def test_blank_reuse_and_legacy_pair(self):
        c = validate(examples.example("tff"))["config"]
        data = archive(c)
        raw = np.zeros((c["steps"], 2, 2))
        # A positive, broadband impulse of unit flux ratio on both planes.
        raw[0,:,:] = 1.
        data.update(rt_sample=raw, rt_reference=raw)
        spec = dict(kind="rt", reflection=0, transmission=1, min_nm=1450, max_nm=1600, samples=3)
        with tempfile.TemporaryDirectory() as folder, patch("photfdtd.gui.worker.setup",
                                                             side_effect=AssertionError):
            path = Path(folder)/"result.npz"
            np.savez(path, **data)
            first = recordings.recalculate(path, spec)
            with np.load(path, allow_pickle=False) as opened:
                second = recordings.recalculate(opened, dict(spec, samples=11))
                with self.assertRaises(recordings.MissingData):
                    recordings.recalculate(opened, dict(spec, reference_keep=[1]))
            self.assertEqual(len(first["T"]), 3)
            self.assertEqual(len(second["T"]), 11)
            np.testing.assert_allclose(second["T"], 1.)
            np.testing.assert_allclose(second["R"], 0.)
        data.pop("capture")
        for role in ("sample", "reference"):
            data[role+"_Ey_Hz"] = data.pop("rt_"+role).reshape(c["steps"], 4)
        self.assertEqual(recordings.recalculate(data, spec), first)
        with self.assertRaises(recordings.MissingData):
            recordings.recalculate(data, dict(spec, transmission=0))
        del data["reference_Ey_Hz"]
        with self.assertRaises(recordings.MissingData):
            recordings.recalculate(data, spec)

    def test_focus_virtual_planes_and_missing_data(self):
        c = validate(examples.example("fwg"))["config"]
        data = archive(c)
        spec = analysis.suggest(c, "focus")
        spec.pop("plane")
        x0 = spec["exit_x"]
        sample = np.ones(c["shape"][:2], dtype=np.complex128)
        data.update(focus_sample=sample, focus_reference=sample.copy())
        sample[x0+20, spec["axis_y"]] = 2j
        near = recordings.recalculate(data, dict(spec, plane_x=x0+20))
        far = recordings.recalculate(data, dict(spec, plane_x=x0+30))
        self.assertEqual(max(near["transverse"]), 4.)
        self.assertEqual(max(far["transverse"]), 1.)
        self.assertEqual(near["peak_nm"], 20*c["spacing_nm"])
        self.assertEqual(near["intensity"], far["intensity"])
        data.pop("focus_reference")
        with self.assertRaises(recordings.MissingData):
            recordings.recalculate(data, dict(spec, plane_x=x0+20))

    def test_planar_examples_have_separate_apertures(self):
        ports = ("waveguide", "sbend", "taper", "ysplitter", "mmi", "directional_coupler", "mzi",
                 "phc_w1", "phc_w0", "ring")
        for kind in ports:
            with self.subTest(kind=kind):
                factory = examples.control if kind in examples.CONTROLS else examples.example
                self.assertNotIn("capture", factory(kind))
                c = validate(factory(kind, capture=True))["config"]
                meta = recordings.describe(c)
                spec = analysis.suggest(c, "ports")
                self.assertEqual(spec["input"], -1)
                self.assertEqual(spec["outputs"], list(range(len(c["detectors"]))))
                with self.assertRaisesRegex(recordings.MissingData, "port_0"):
                    recordings.recalculate(archive(c), spec)
                self.assertGreaterEqual(len(meta["windows"]), 1+len(spec["outputs"]))
        for kind in ("arc", "fiber", "box"):
            self.assertNotIn("capture", examples.example(kind, capture=True))


if __name__ == "__main__":
    unittest.main()
