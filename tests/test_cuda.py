"""CUDA integration regressions. Run from the checkout with python tests/test_cuda.py."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ["MPLBACKEND"] = "Agg"

import photfdtd
from photfdtd import fdtd
from photfdtd.fdtd import _cuda

try:
    import torch
except ImportError:
    torch = None


def make_grid(folder):
    simulation = photfdtd.Grid(33, 27, 19, folder=str(folder), set_PML=False)
    grid = simulation._grid
    grid[:3, :, :] = fdtd.PML()
    grid[:, -3:, :] = fdtd.PML()
    grid[:, :, -3:] = fdtd.PML()
    grid[8:21, 6:15, 3:10] = fdtd.Object(2.25)
    grid[9:10, 3:24, 6:7] = fdtd.LineSource(period=17, waveform="gaussian", real_EH_unit=False)
    grid[14:15, 2:23, 6:7] = fdtd.LineDetector(name="out")
    return simulation


def change_graph_inputs(grid, phase):
    if phase == 1:
        grid.E = grid.E.clone()
        grid.time_step *= 0.995
    elif phase == 2:
        grid[4:14, 5:10, 3:8] = fdtd.Object(3.25, priority_matrix=2)
    elif phase == 4:
        grid.boundaries[0]._phi_E = grid.boundaries[0]._phi_E.clone()
        grid.boundaries.reverse()


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA PyTorch")
class CudaRegression(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for name in ("PHOTFDTD_CUDA", "PHOTFDTD_CUDA_MATERIALS", "PHOTFDTD_CUDA_GRAPH",
                     "PHOTFDTD_CUDA_LAYOUT"):
            os.environ.pop(name, None)
        self.addCleanup(fdtd.set_backend, "numpy")

    def assert_fields_equal(self, actual, expected):
        for component in ("E", "H"):
            torch.testing.assert_close(getattr(actual, component), getattr(expected, component),
                                       rtol=0, atol=0)

    def test_material_id_capacity(self):
        fdtd.set_backend("torch.cuda.float64")
        for count in (65536, 65537):
            with self.subTest(count=count):
                eps = torch.arange(1, count + 1, device="cuda", dtype=torch.float64).reshape(count, 1, 1)
                grid = fdtd.Grid((count, 1, 1), permittivity=eps)
                if count == 65536:
                    self.assertEqual(grid._material_ids.element_size(), 2)
                    self.assertEqual(len(grid._material_table), count)
                else:
                    self.assertIsNone(grid._material_ids)
                expected = torch.ones_like(eps) / eps
                self.assertTrue(torch.equal(grid.inverse_permittivity_region(...)[..., 0], expected))
                with patch.dict(os.environ, PHOTFDTD_CUDA_MATERIALS="0"):
                    reference = fdtd.Grid(grid.shape, permittivity=eps)
                for model in (grid, reference):
                    model.H[::2, :, :, 1] = 1
                    model.step()
                self.assert_fields_equal(grid, reference)

    def test_graph_invalidation_and_detectors(self):
        for precision in ("float32", "float64"):
            with self.subTest(precision=precision), tempfile.TemporaryDirectory() as temp:
                fdtd.set_backend("torch.cuda." + precision)
                folder = Path(temp)
                first, second = torch.cuda.Stream(), torch.cuda.Stream()
                with torch.cuda.stream(first):
                    active = make_grid(folder / "active")
                    with patch.dict(os.environ, PHOTFDTD_CUDA_MATERIALS="0"):
                        reference = make_grid(folder / "reference")
                grid, dense = active._grid, reference._grid
                for phase in range(5):
                    if phase == 3:
                        second.wait_stream(first)
                    with torch.cuda.stream(first if phase < 3 else second):
                        change_graph_inputs(grid, phase)
                        change_graph_inputs(dense, phase)
                        grid.run(27, progress_bar=False)
                        for electric in (True, False):
                            self.assertIsNotNone(_cuda._graphs[grid][electric][1])
                        with patch.dict(os.environ, PHOTFDTD_CUDA_GRAPH="0"):
                            dense.run(27, progress_bar=False)
                        self.assert_fields_equal(grid, dense)
                second.synchronize()
                for field in ("E", "H"):
                    name = f"out_{field}.h5"
                    with h5py.File(folder / "active" / name) as result:
                        samples = result[field][...]
                    self.assertEqual(len(samples), 135)
                    self.assertTrue(np.any(samples))
                    with h5py.File(folder / "reference" / name) as expected:
                        np.testing.assert_array_equal(samples, expected[field][...])

                active.save_simulation()
                self.assertIsNotNone(grid._material_ids)
                restored = photfdtd.Grid.read_simulation(str(folder / "active"))._grid
                self.assertIsNotNone(restored._material_ids)
                for model in (restored, dense):
                    model.inverse_permittivity[1, 1, 1, 0] = 0.25
                    model.step()
                self.assertIsNone(restored._material_ids)
                self.assert_fields_equal(restored, dense)


if __name__ == "__main__":
    unittest.main(verbosity=2)
