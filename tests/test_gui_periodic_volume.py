"""Double-periodic transverse unit cells and bounded 3D field acquisition."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from photfdtd.gui import _spool, analysis, examples, project, worker
from photfdtd.gui.remesh import remesh


class SlabVolumeTests(unittest.TestCase):
    def test_matching_layers_and_staggered_pml(self):
        for name in ("tff", "grating"):
            with self.subTest(name=name):
                c = project.validate(examples.example(name, dimension=3))["config"]
                c["backend"] = "numpy"
                ref = examples.example(name, dimension=2)
                self.assertEqual(c["shape"][1:], [8,8])
                np.testing.assert_array_equal(analysis.indices(c)[:,0],
                                              analysis.indices(ref)[:,0])
                grid = worker.setup(c)
                dt = grid.time_step
                self.assertAlmostEqual(dt * 299792458 / 1.e-8, .99/np.sqrt(3))
                self.assertEqual(sum(hasattr(w, "sigmaE") for w in grid.boundaries), 2)
                for _ in range(180):
                    grid.step()
                for f in (grid.E, grid.H):
                    self.assertGreater(np.max(abs(f)), 0)
                    self.assertEqual(np.max(abs(f-f[:, :1, :1, :])), 0)

    def test_cross_section_and_remesh(self):
        for name in ("tff", "grating"):
            c = project.validate(examples.example(name, dimension=3))["config"]
            finer = remesh(c, 8)["config"]
            self.assertEqual(finer["shape"][1:], [10,10])
            self.assertEqual(finer["sources"][0]["size"], [1,10,10])
            restored = remesh(finer, 10)["config"]
            for k in ("shape","pml","objects","detectors","sources"):
                self.assertEqual(restored[k], c[k])
            del c["optical"]
            for key, plan in (("capture", dict(kind="rt")),
                              ("analysis", dict(kind="rt", reflection=0, transmission=1))):
                sample = project.validate(dict(c, **{key: plan}))["config"]
                for group in ("sources","objects"):
                    for a in (1,2):
                        bad = deepcopy(sample)
                        bad[group][0]["size"][a] -= 1
                        with self.assertRaises(ValueError):
                            project.validate(bad)

    def test_spatial_streamed_without_optical_plan(self):
        c = dict(project.DEFAULT, backend="numpy", steps=48)
        c["detectors"] = [dict(name="P", type="block", position=[18,29,17],
                              size=[1,12,6],component="Ey")]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            with patch.object(_spool,"STREAM_AT",1):
                info = project.validate(c)
                self.assertTrue(info["recording"]["streamed"])
                self.assertGreater(info["temporary_mib"],0)
                project.save(d/"config.json",c)
                worker.solve(d)
            with np.load(d/"result.npz") as result:
                self.assertEqual(result["probe_0"].shape,(1,12,6,48))
                self.assertGreater(np.max(abs(result["probe_0"])),0)
                for i, label in enumerate(("Ex","Ey","Ez","Hx","Hy","Hz")):
                    key = "probe_0" if label=="Ey" else "probe_0_"+label
                    np.testing.assert_array_equal(result[key][..., -1],
                        result[label[0]][18:19,29:41,17:23,i%3])
