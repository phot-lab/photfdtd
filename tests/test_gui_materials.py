"""GUI table interpolation and conductivity checks. No solver outside the worker grid."""
from pathlib import Path
import sys
import os
import math
import json
import unittest
from unittest.mock import patch

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd import fdtd
from photfdtd.gui import materials


def model(backend="numpy"):
    return dict(backend=backend, shape=[20, 12, 8], spacing_nm=40, background_n=1.6,
                sources=[dict(wavelength_nm=1550)], objects=[])


def host(x):
    return x if isinstance(x, (np.ndarray, np.generic)) else x.detach().cpu().numpy()


class Tables(unittest.TestCase):
    def test_catalog_and_endpoints(self):
        rows = materials.catalog()
        self.assertEqual(len(rows), 28)
        for row in rows:
            low, high = row["min_nm"], row["max_nm"]
            for wl in (low, (low + high) / 2, high):
                data = materials.lookup(row["id"], wl)
                self.assertGreater(data["n"], 0.)
                self.assertGreaterEqual(data["k"], 0.)
                json.dumps(data, allow_nan=False)
            for wl in (low - 1, high + 1):
                with self.assertRaises(ValueError):
                    materials.lookup(row["id"], wl)
        with self.assertRaises(ValueError):
            materials.lookup("../materials/Si", 1550)

    def test_independent_n_and_k_and_conductivity(self):
        self.assertEqual(materials.lookup("Si", 1550)["n"], 3.4757)
        self.assertAlmostEqual(materials.lookup("Si", 1525)["n"], (3.4799 + 3.4757) / 2)
        self.assertFalse(materials.lookup("Si", 1550)["has_k"])
        water = materials.lookup("H2O", 1150)
        self.assertEqual(water["max_nm"], 1600)
        self.assertAlmostEqual(water["k"], (8.96e-6 + 8.65e-6) / 2)
        ge = materials.lookup("Ge", 1550)
        self.assertAlmostEqual(ge["k"], 0.00027)
        eps = complex(ge["n"], ge["k"])**2
        self.assertAlmostEqual(ge["epsilon_r"], eps.real)
        omega = 2 * math.pi * 299792458 / 1.55e-6
        self.assertAlmostEqual(ge["conductivity_s_m"] / (omega * 8.8541878176e-12),
                               eps.imag, places=11)

    def test_legacy_refresh_and_refusals(self):
        c = model()
        self.assertEqual(c, materials.resolve_config(c))
        c["background_material"] = "H2O"
        d = materials.resolve_config(c)
        self.assertAlmostEqual(d["background_k"], 0.000149248)
        self.assertNotIn("background_k", c)
        c["sources"].append(dict(wavelength_nm=1480))
        with self.assertRaises(ValueError):
            materials.resolve_config(c)
        c["sources"].pop()
        c["background_material"] = "Au"
        self.assertFalse(materials.lookup("Au", 1550)["supported"])
        with self.assertRaises(ValueError):
            materials.resolve_config(c)
        c = model("torch.cuda.float32")
        for k in (-0.02, 1e-12, float("nan")):
            c["background_k"] = k
            with self.assertRaises(ValueError):
                materials.resolve_config(c)


class LossUpdates(unittest.TestCase):
    def tearDown(self):
        fdtd.set_backend("numpy")

    def test_zero_loss_legacy_and_overlap(self):
        fdtd.set_backend("numpy")
        c = model()
        old = fdtd.Grid(tuple(c["shape"]), grid_spacing=40e-9, permittivity=1.6**2)
        new = materials.create_grid(fdtd, c)
        region = (slice(2, 6), slice(3, 6), slice(1, 3))
        obj = dict(start=[2, 3, 1], size=[4, 3, 2], n=2.1, k=0.)
        old[region] = fdtd.Object(permittivity=2.1**2, priority_matrix=1)
        materials.register_object(fdtd, new, c, obj, 1)
        old.E[3, 4, 1, 2] = new.E[3, 4, 1, 2] = 1.
        for _ in range(4):
            old.step()
            materials.apply_loss(new)
            new.step()
        np.testing.assert_array_equal(new.E, old.E)
        np.testing.assert_array_equal(new.H, old.H)

    def check_medium(self, backend):
        fdtd.set_backend(backend)
        c = model(backend)
        c["background_k"] = 0.15
        grid = materials.create_grid(fdtd, c)
        # Constant tangential E is incompatible with the new reflecting outer
        # wall. Use periodic axes to isolate exactly uniform analytical decay.
        for axis in range(3):
            grid[tuple(0 if i == axis else slice(None) for i in range(3))] = fdtd.PeriodicBoundary()
        grid.E[...] = 1
        eps = 1.6**2 - 0.15**2
        s = 2 * math.pi * 299792458 * grid.time_step * 1.6 * 0.15 / (1.55e-6 * eps)
        expected = ((1 - s) / (1 + s))**12
        for _ in range(12):
            materials.apply_loss(grid)
            grid.step()
        tol = 2e-6 if backend.endswith("32") else 1e-12
        np.testing.assert_allclose(host(grid.E), expected, rtol=tol)
        self.assertLess(expected, 0.9)

        # Use regular, nonperiodic kernels for the independent local curl check.
        grid = materials.create_grid(fdtd, c)
        # A later mask keeps the earlier lossy material under zero entries.
        obj = dict(start=[2, 3, 1], size=[4, 3, 2], n=2.1, k=0.07)
        materials.register_object(fdtd, grid, c, obj, 1)
        mask = np.zeros((4, 3, 2), dtype=np.uint8)
        mask[1] = 1
        mask[2] = 2
        materials.register_object(fdtd, grid, c, dict(obj, n=3.1, k=0., n2=1.46), 2, mask)
        record = host(grid.inverse_permittivity_region((slice(2, 6), 3, 1)))[:, 0]
        eps1 = 2.1**2 - 0.07**2
        s1 = 2 * math.pi * 299792458 * grid.time_step * 2.1 * 0.07 / (1.55e-6 * eps1)
        v = 1 / (eps1 * (1 + s1))
        np.testing.assert_allclose(record, [v, 3.1**-2, 1.46**-2, v], rtol=tol)
        grid.E[...] = 1.
        materials.apply_loss(grid)
        decay = (1 - s1) / (1 + s1)
        np.testing.assert_allclose(host(grid.E[2:6, 3, 1, 0]), [decay, 1, 1, decay], rtol=tol)
        np.testing.assert_allclose(host(grid.E[0, 0, 0]), (1 - s) / (1 + s), rtol=tol)
        # Nonzero curl at one lossy cell also checks the coefficient on
        # the H difference after material registration and kernel redispatch.
        grid.H[...] = 0.
        grid.H[2, 4, 1, 2] = 1.
        grid.step()
        expected_ex = decay + 299792458 * grid.time_step / grid.grid_spacing * v
        np.testing.assert_allclose(host(grid.E[2, 4, 1, 0]), expected_ex, rtol=tol)

    def test_numpy(self):
        self.check_medium("numpy")

    def test_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is not installed")
        for precision in ("float32", "float64"):
            with self.subTest(precision=precision):
                self.check_medium("torch." + precision)

    @unittest.skipUnless(os.environ.get("PHOTFDTD_TEST_CUDA") == "1", "CUDA opt-in")
    def test_cuda(self):
        for precision in ("float32", "float64"):
            with self.subTest(precision=precision), patch.dict(os.environ, PHOTFDTD_CUDA_SLAB="4"):
                self.check_medium("torch.cuda." + precision)


if __name__ == "__main__":
    unittest.main()
