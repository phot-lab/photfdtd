"""CPU regressions for FDE stencils and the checked PML factorization."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sparse

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd.philsol import eigen_build, solve


def direct_operator(k, fields):
    """Evaluate the unsplit products before the material-jump rearrangement."""
    x, y, z = (fields[name] for name in ("epsx", "epsy", "epszi"))
    ax, ay, cx, cy = (fields[name] for name in ("ux", "uy", "vx", "vy"))
    xy = (cx @ cy - cy @ cx) / k**2
    return sparse.bmat([
        [k**2*x + cy @ ay + ax @ z @ (cx @ x + xy @ ay),
         ax @ z @ (cy @ y - xy @ ax) - cy @ ax],
        [ay @ z @ (cx @ x + xy @ ay) - cx @ ay,
         k**2*y + cx @ ax + ay @ z @ (cy @ y - xy @ ax)],
    ], format="csr")


class ModeOperatorTest(unittest.TestCase):
    def test_complex_anisotropic_material_and_stretched_boundaries(self):
        rng = np.random.default_rng(7)
        n = 1.45 + rng.random((17, 16, 3)) + 0.01j * rng.random((17, 16, 3))
        k = 2 * np.pi / 1.55
        walls = dict(x_boundary_low="pml", x_thickness_low=4,
                     y_boundary_high="pml", y_thickness_high=3)
        for options in ({}, walls):
            with self.subTest(pml=bool(options)):
                matrix, fields = eigen_build(k, n, 0.025, 0.022, **options)
                expected = direct_operator(k, fields)
                delta = matrix - expected
                error = np.max(np.abs(delta.data), initial=0)
                self.assertLess(error, 1e-14 * np.max(np.abs(expected.data)))

    def test_exact_uniform_cancellation_preserves_small_index_step(self):
        n = np.full((17, 16, 3), 1.44)
        count = n.shape[0] * n.shape[1]
        cell = 5 + 6 * n.shape[0]
        uniform, _ = eigen_build(4, n, 0.025, 0.022)
        self.assertEqual(uniform[cell, count + cell], 0)
        n[5, 6, 1] += 1e-14
        perturbed, _ = eigen_build(4, n, 0.025, 0.022)
        self.assertNotEqual(perturbed[cell, count + cell], 0)

    def test_low_precision_reciprocal_keeps_original_products(self):
        for dtype in (np.float16, np.float32, np.complex64):
            with self.subTest(dtype=dtype):
                n = np.full((17, 16, 3), 1.44, dtype=dtype)
                n[5:12, 7:11] = 3.48
                matrix, fields = eigen_build(4, n, 0.025, 0.022)
                delta = matrix - direct_operator(4, fields)
                self.assertLess(np.max(np.abs(delta.data), initial=0), 1e-10)

    def test_nested_order_is_a_permutation(self):
        for shape in ((1, 7), (12, 1), (7, 8), (8, 7), (17, 23)):
            with self.subTest(shape=shape):
                order = solve._grid_order(shape)
                np.testing.assert_array_equal(np.sort(order), np.arange(2 * np.prod(shape)))


class CheckedSolveTest(unittest.TestCase):
    def setUp(self):
        self.matrix = sparse.diags(np.arange(1, 73, dtype=complex), format="csr")
        self.matrix._photfdtd_shape = (6, 6)
        self.matrix._photfdtd_sparse_coupling = True

    def check_mode(self):
        beta, ex, ey = solve.solve(self.matrix, np.sqrt(42.1), np.ones(72), neigs=1)
        np.testing.assert_allclose(beta**2, [42.0], atol=1e-12, rtol=0)
        v = np.concatenate((ex[0], ey[0]))
        self.assertLess(np.linalg.norm(self.matrix @ v - 42 * v), 1e-11)

    def test_success_avoids_second_factorization(self):
        with patch.object(solve, "_nested_inverse", side_effect=AssertionError):
            self.check_mode()

    def test_factorization_failure_retries_with_nested_order(self):
        original = solve.linalg.splu

        def fail_first(*args, **kwargs):
            if "diag_pivot_thresh" in kwargs:
                raise RuntimeError("singular pivot")
            return original(*args, **kwargs)

        with patch.object(solve.linalg, "splu", side_effect=fail_first) as factor:
            self.check_mode()
            self.assertEqual(factor.call_count, 2)

    def test_bad_eigenvectors_are_rejected(self):
        original = solve.linalg.eigs
        with patch.object(solve.linalg, "eigs") as eigen:
            eigen.side_effect = [(np.array([42.]), np.ones((72, 1))),
                                 original(self.matrix, 1, sigma=42.1, v0=np.ones(72))]
            self.check_mode()
            self.assertEqual(eigen.call_count, 2)


if __name__ == "__main__":
    unittest.main()
