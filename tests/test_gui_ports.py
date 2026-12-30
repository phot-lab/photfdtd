"""Port-mode, wall-coefficient and project-compatibility checks."""
from copy import deepcopy
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd import fdtd
from photfdtd.gui.examples import example
from photfdtd.gui.project import load, save, validate
from photfdtd.gui.worker import host, setup, slab_mode


class PortTests(unittest.TestCase):
    def tearDown(self):
        fdtd.set_backend("numpy")

    def test_progress_snapshot_contention(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            save(path, 1)
            replace = Path.replace
            calls = []

            def busy(src, dst):
                calls.append(load(dst))
                if len(calls) == 1:
                    raise PermissionError("reader holds previous snapshot")
                return replace(src, dst)

            with patch.object(Path, "replace", busy):
                save(path, 2)
            self.assertEqual(calls, [1, 1])
            self.assertEqual(load(path), 2)

    def test_slab_and_old_projects(self):
        c = example("waveguide")
        # Archived out-of-plane launches still use the prior scalar eigensystem.
        c["sources"][0]["polarization"] = "z"
        c["detectors"][0]["component"] = "Ez"
        old = deepcopy(c)
        del old["schema_version"]
        for saved in (old, dict(old, pml_model="legacy")):
            with self.assertWarnsRegex(RuntimeWarning, "matched PML"):
                self.assertEqual(validate(saved)["config"], c)
            self.assertNotIn("schema_version", saved)
        self.assertEqual(validate(dict(old, pml_model="matched"))["config"], c)
        self.assertNotIn("pml_model", c)
        with self.assertRaises(ValueError):
            validate(dict(c, pml_model="invalid"))
        grid = setup(c)
        src = grid.sources[0]
        mode = src.profile
        self.assertEqual(len(mode), c["sources"][0]["size"][1])
        self.assertAlmostEqual(np.max(mode), 1.)
        np.testing.assert_allclose(mode, mode[::-1], atol=1e-13)
        y = src.y
        self.assertEqual(y, list(range(y[0], y[0]+len(mode))))
        dx, dt = c["spacing_nm"]*1e-9, grid.time_step
        epsilon = 1/grid.inverse_permittivity[src.x[0], y, 0, 2]
        k = 2*dx/(fdtd.c*dt)*np.sin(np.pi*fdtd.c*dt/1550e-9)
        action = np.diff(np.pad(mode, 1), n=2) + k*k*epsilon*mode
        value = (mode @ action)/(mode @ mode)
        np.testing.assert_allclose(action, value*mode, atol=1e-13)
        self.assertGreater(value, k*k*epsilon[0])
        with self.assertRaises(ValueError):
            slab_mode(np.ones(24), dx, dt, 1550e-9)
        for change in (dict(polarization="x"), dict(size=[2, 1, 1])):
            bad = dict(c, sources=[dict(c["sources"][0], **change)])
            with self.assertRaises(ValueError):
                validate(bad)

    def run_grid(self, backend, dense, **env):
        with patch.dict(os.environ, env):
            fdtd.set_backend(backend)
            g = fdtd.Grid((13, 11, 9), grid_spacing=40e-9, permeability=1.37,
                          permittivity=2.25)
            rng = np.random.default_rng(9)
            if dense:
                g.inverse_permeability[:] = fdtd.backend.array(rng.uniform(.4, .95, g.H.shape))
            for axis in range(3):
                for side in (slice(0, 3), slice(-3, None)):
                    region = [slice(None)]*3
                    region[axis] = side
                    g[tuple(region)] = fdtd.PML()
            for field in (g.E, g.H):
                field[:] = fdtd.backend.array(rng.normal(size=field.shape))
            for _ in range(8):
                g.step()
            return np.stack((host(g.E), host(g.H)))

    def test_matches_numpy(self):
        for dense in (False, True):
            reference = self.run_grid("numpy", dense, PHOTFDTD_CPU="0")
            np.testing.assert_allclose(self.run_grid("numpy", dense), reference, atol=1e-12)
            if os.getenv("PHOTFDTD_TEST_NUMBA") == "1":
                actual = self.run_grid("numpy", dense, PHOTFDTD_CPU="numba")
                np.testing.assert_allclose(actual, reference, atol=1e-12)
            if os.getenv("PHOTFDTD_TEST_CUDA") == "1":
                for backend, options in [
                    ("torch.float64", {}),
                    ("torch.cuda.float64", dict(PHOTFDTD_CUDA="0")),
                    ("torch.cuda.float64", dict(PHOTFDTD_CUDA_PML="0")),
                    ("torch.cuda.float64", dict(PHOTFDTD_CUDA_PML="fused")),
                    ("torch.cuda.float64", dict(PHOTFDTD_CUDA_SLAB="4")),
                ]:
                    with self.subTest(backend=backend, dense=dense, options=options):
                        actual = self.run_grid(backend, dense, **options)
                        np.testing.assert_allclose(actual, reference, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
