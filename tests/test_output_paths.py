"""Output location checks isolated from the actual workbench and user profile."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import photfdtd
from photfdtd import _paths
from photfdtd.gui.jobs import Jobs


class OutputPaths(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.base = self.home / "data root"
        for context in (patch.object(Path, "home", return_value=self.home),
                        patch.dict(os.environ, PHOTFDTD_DATA_DIR=str(self.base))):
            context.start()
            self.addCleanup(context.stop)

    def test_precedence_and_no_implicit_writes(self):
        target = self.home / "other"
        settings = self.home / ".photfdtd" / "gui-settings.json"
        settings.parent.mkdir()
        settings.write_text(json.dumps({"path":str(target), "history":[]}), encoding="utf-8")
        self.assertEqual(_paths.results_root(), self.base)
        del os.environ["PHOTFDTD_DATA_DIR"]
        self.assertEqual(_paths.results_root(), target)
        self.assertFalse(target.exists())
        for data in ("{", '{"path":"relative"}', " "*262144 + settings.read_text(encoding="utf-8")):
            settings.write_text(data, encoding="utf-8")
            self.assertEqual(_paths.results_root(), _paths.default_root())
        self.assertFalse(self.base.exists())

    def test_grid_checkpoint_and_modes(self):
        a = photfdtd.Grid(5, 6, 1)
        b = photfdtd.Grid(5, 6, 1)
        self.assertNotEqual(a.folder, b.folder)
        self.assertEqual(a.folder, a._grid.folder)
        self.assertEqual(Path(a.folder).parent, self.base/"python")
        a.save_simulation()
        self.assertTrue((Path(a.folder)/"saved_grid.h5").is_file())
        self.assertEqual(photfdtd.Grid.read_simulation(a.folder).folder, a.folder)
        mode = photfdtd.Solve(a, axis="z")
        self.assertEqual(mode.filepath, a.folder)
        mode.plot()
        self.assertTrue((Path(a.folder)/"index_z=0.png").is_file())
        self.assertEqual(Jobs(self.base).list(), [])

    def test_explicit_paths(self):
        custom = self.home / "explicit"
        grid = photfdtd.Grid(5, 6, 1, folder=custom, foldername="ignored")
        self.assertEqual(Path(grid.folder), custom)
        out = custom / "modes"
        photfdtd.Solve(grid, axis="z", filepath=out).plot()
        self.assertTrue((out / "index_z=0.png").is_file())
        with patch("photfdtd.grid.os.getcwd", return_value=str(self.home)):
            named = photfdtd.Grid(5, 6, 1, foldername="relative")
            self.assertEqual(Path(named.folder), self.home / "relative")
        self.assertFalse(self.base.exists())

    def test_low_level_opt_in(self):
        grid = photfdtd.fdtd.Grid((5, 6, 1))
        self.assertIsNone(grid.folder)
        self.assertFalse(self.base.exists())
        folder = Path(grid.save_simulation("demo"))
        self.assertEqual(folder.parent, self.base/"python")
        self.assertNotEqual(Path(grid.save_simulation("demo")), folder)
        explicit = self.home/"low"
        grid = photfdtd.fdtd.Grid((5, 6, 1), folder=explicit)
        self.assertEqual(Path(grid.save_simulation()), explicit)

    def test_index_plot(self):
        index = photfdtd.Index(data=[[1.4,1.45], [1.6,1.44]])
        with patch("photfdtd.index.plt.show"):
            index.plot()
            index.plot(filepath=self.home)
        self.assertEqual(len(list((self.base/"python").glob("index_*/wl-Re(index).png"))), 1)
        self.assertTrue((self.home/"wl-Re(index).png").is_file())


if __name__ == "__main__":
    unittest.main()
