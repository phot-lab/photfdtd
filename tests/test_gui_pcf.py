"""Finite-window solid-core PCF physics and plotting contract."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd.gui import pcf


class PCFModes(unittest.TestCase):
    def test_two_polarizations_and_consistent_raster(self):
        from scipy.ndimage import label

        indices = []
        for polarization in ("y", "z"):
            cfg = dict(rings=2, polarization=polarization)
            pre = pcf.preview(cfg)
            result = pcf.solve(cfg)
            json.dumps(result, allow_nan=False)
            for field in ("index", "shape", "extent_um", "config"):
                self.assertEqual(result[field], pre[field])
            self.assertEqual(result["holes"], 18)
            self.assertEqual(label(np.array(pre["index"]) < 1.25)[1], 19)
            self.assertGreater(result["polarization_fraction"], .99)
            self.assertGreater(result["power_core_fraction"], .85)
            self.assertLess(result["edge_fraction"], 1e-5)
            self.assertLess(result["residual"], 1e-8)
            self.assertAlmostEqual(result["neff"], 1.419, delta=.002)
            indices.append(result["neff"])
            fields = [np.asarray(result[k]) for k in ("Ex", "Ey", "Ez")]
            self.assertGreater(np.linalg.norm(fields[0]), 0.)
            np.testing.assert_allclose(sum(f*f for f in fields), np.asarray(result["magnitude"])**2,
                                       atol=1e-12)
        self.assertAlmostEqual(*indices, delta=.0005)

    def test_no_fdtd_registration(self):
        from photfdtd.gui.devices import BY_TYPE
        from photfdtd.gui.examples import example
        from photfdtd.gui.project import validate

        self.assertTrue({"pcf", "photonic_crystal_fiber"}.isdisjoint(BY_TYPE))
        with self.assertRaises(ValueError):
            validate(pcf.DEFAULT)
        cfg = example("waveguide")
        cfg["objects"][0]["type"] = "pcf"
        with self.assertRaisesRegex(ValueError, "Unknown component"):
            validate(cfg)

    def test_default_mesh_and_limits(self):
        model = pcf.validate({})
        self.assertEqual(model["shape"], [109, 109])
        self.assertEqual(model["config"], pcf.DEFAULT)
        for invalid in (dict(rings=1), dict(rings=True), dict(spacing_nm=20),
                        dict(n_hole=1.8), dict(diameter_um=.3), dict(spacing_nm=200),
                        dict(polarization="x"), dict(type="hc_arf"),
                        dict(wavelength_nm=float("nan"))):
            with self.assertRaises(ValueError):
                pcf.validate(invalid)


if __name__ == "__main__":
    unittest.main()

