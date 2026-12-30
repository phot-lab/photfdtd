"""SOI dimensional and radiation-channel regressions, without launching FDTD."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd.gui import examples, mode_solver, project, soi
from photfdtd.gui._vector_port import _light_line, vector_mode


class SOIExamples(unittest.TestCase):
    def test_full_cross_section(self):
        for kind in sorted(soi.SOI):
            for dx in (20, 10):
                with self.subTest(kind=kind, dx=dx):
                    c = examples.example(kind, dx, dimension=3)
                    self.assertEqual(project.validate(c)["config"], c)
                    self.assertEqual(examples.dimensions(kind), [3])
                    self.assertEqual(c["background_n"], 1.)
                    self.assertEqual(c["schema_version"], 2)
                    self.assertTrue(c["yee_average"])
                    self.assertEqual(c["sources"][0]["profile"], "mode")
                    self.assertEqual(c["sources"][0]["polarization"], "y")
                    self.assertEqual(c["sources"][0]["wavelength_nm"], 1550)
                    info = mode_solver.preview(soi.section(c))
                    self.assertTrue(info["uniform"])
                    np.testing.assert_allclose(info["extent_um"], [.38, 1.64, 1.48, 2.74])
                    # Inspect the actual voxel assignment used at the mode plane.
                    eps = np.array(info["index"])**2
                    z0 = (2000-1480)//dx
                    np.testing.assert_allclose(eps[:z0], soi.OXIDE**2)
                    fill = (eps[z0:] - 1.)/(soi.SILICON**2 - 1.)
                    height = fill.sum(axis=0)*dx
                    nominal = np.full(height.shape, 90 if kind == "soi_rib" else 0)
                    nominal[(760-380)//dx:(1260-380)//dx] = 220
                    np.testing.assert_allclose(height, nominal, atol=1e-10)
                    if dx == 10:
                        self.assertTrue(np.all((fill == 0.) | (fill == 1.)))
                    self.assertEqual(c["objects"][0]["size"][2]*dx, 2000)

    def test_rib_slab_channel(self):
        c = soi.example("soi_rib")
        index = np.array(mode_solver.preview(soi.section(c))["index"]).T
        k = 2*np.pi*20/1550
        eps = index**2
        eu = mode_solver._avg(eps, 1, -1, False)
        ev = mode_solver._avg(eps, 0, -1, False)
        ea = mode_solver._avg(eu, 0, -1, False)
        cutoff = _light_line(eu, ev, ea, k)
        self.assertGreater(cutoff, (k*soi.OXIDE)**2)
        self.assertLess(cutoff, (k*soi.SILICON)**2)
        self.assertAlmostEqual(_light_line(ev.T, eu.T, ea.T, k), cutoff)
        for field in (eu, ev, ea):
            field[:] = field[0]
        self.assertAlmostEqual(_light_line(eu, ev, ea, k), (k*soi.SILICON)**2)
        with self.assertRaisesRegex(ValueError, "Include the core"):
            vector_mode(np.stack((eu, ev, ea), -1), 20e-9, None, 1550e-9, 0)

    def test_explicit_resolution_only(self):
        for kind in soi.SOI:
            with self.assertRaises(ValueError):
                examples.example(kind, dimension=2)
            with self.assertRaises(ValueError):
                examples.example(kind, 40)

    def test_archive_recreates_the_actual_slab(self):
        with tempfile.TemporaryDirectory() as dest:
            target = Path(dest)/"library.zip"
            examples.export_projects(target, include_soi=True)
            with ZipFile(target) as archive:
                for kind in soi.SOI:
                    for suffix, dx in (("", 20), ("_10nm", 10)):
                        self.assertEqual(json.loads(archive.read(kind+suffix+".json")),
                                         soi.example(kind, dx))


if __name__ == "__main__":
    unittest.main()
