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
from photfdtd.fdtd._symmetry import MirrorDomain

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
                     "PHOTFDTD_CUDA_LAYOUT", "PHOTFDTD_CUDA_MIRROR", "PHOTFDTD_CUDA_PML",
                     "PHOTFDTD_CUDA_SLAB"):
            os.environ.pop(name, None)
        self.addCleanup(fdtd.set_backend, "numpy")

    def assert_fields_equal(self, actual, expected):
        for component in ("E", "H"):
            torch.testing.assert_close(getattr(actual, component), getattr(expected, component),
                                       rtol=0, atol=0)

    def test_gaussian_plane_on_each_axis(self):
        def launch(backend, normal, polarization):
            fdtd.set_backend(backend)
            grid = fdtd.Grid((15, 16, 17))
            spans = [slice(2, 11), slice(3, 13), slice(2, 14)]
            spans[normal] = slice(5, 6)
            source = fdtd.PlaneSource(period=25, amplitude=1.25, phase_shift=0.6,
                                      polarization="xyz"[polarization], waveform="gaussian",
                                      real_EH_unit=False)
            grid[tuple(spans)] = source
            if backend.startswith("torch.cuda"):
                self.assertTrue(source.profile.is_cuda)
                self.assertEqual(source.profile.device, grid.E.device)
                self.assertEqual(source.profile.dtype, grid.E.dtype)
            grid.step()
            return tuple(fdtd.backend.numpy(a).copy() for a in (source.profile, grid.E, grid.H))

        for axis in range(3):
            for pol in ((axis+1)%3, (axis+2)%3):
                reference = launch("numpy", axis, pol)
                shape = reference[0].shape
                transverse = [i for i in range(3) if i != axis]
                coords = [np.linspace(-2, 2, shape[i]) for i in transverse]
                r2 = coords[0][:, None]**2 + coords[1][None, :]**2
                expected = 1.25 * np.exp(-0.5 * (r2 - r2.min()))
                np.testing.assert_allclose(reference[0].squeeze(axis), expected, rtol=2e-14)
                for dtype, tol in (("float32", 3e-6), ("float64", 1e-12)):
                    with self.subTest(axis=axis, polarization=pol, dtype=dtype):
                        actual = launch("torch.cuda." + dtype, axis, pol)
                        for gpu, cpu in zip(actual, reference):
                            np.testing.assert_allclose(gpu, cpu, rtol=tol, atol=tol*0.05)

    def test_gc_during_graph_capture(self):
        """An unreachable previous grid must not reset CUDA during capture."""
        import gc
        import weakref

        fdtd.set_backend("torch.cuda.float64")
        def model():
            grid = fdtd.Grid((18, 11, 7))
            grid[:3, :, :] = fdtd.PML()
            grid.E[8, 5, 3, 1] = 1.
            return grid

        old, new = model(), model()
        old.step()
        self.assertIn(old, _cuda._graphs)
        previous = weakref.ref(old)
        original = _cuda._launch
        pinned = []
        def force_gc(*args):
            if not pinned and torch.cuda.is_current_stream_capturing():
                gc.collect()
                pinned.append(previous() is not None)
            return original(*args)

        enabled = gc.isenabled()
        gc.disable()
        try:
            del old
            with patch.object(_cuda, "_launch", force_gc):
                new.step()
        finally:
            if enabled:
                gc.enable()
        self.assertEqual(pinned, [True])
        gc.collect()
        self.assertIsNone(previous())
        self.assertTrue(all(record[1] is not None for record in _cuda._graphs[new].values()))
        with patch.dict(os.environ, PHOTFDTD_CUDA_GRAPH="0"):
            direct = model()
            direct.step()
        self.assert_fields_equal(new, direct)

    def test_material_id_capacity(self):
        fdtd.set_backend("torch.cuda.float64")
        for count in (256, 257, 65536, 65537):
            with self.subTest(count=count):
                eps = torch.arange(1, count + 1, device="cuda", dtype=torch.float64).reshape(count, 1, 1)
                grid = fdtd.Grid((count, 1, 1), permittivity=eps)
                if count <= 65536:
                    self.assertEqual(grid._material_ids.element_size(), 1 if count <= 256 else 2)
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

    def test_material_promotion_preserves_preexisting_ids(self):
        fdtd.set_backend("torch.cuda.float32")
        shape = (258, 1, 1)
        grid = fdtd.Grid(shape)
        with patch.dict(os.environ, PHOTFDTD_CUDA_MATERIALS="0"):
            reference = fdtd.Grid(shape)
        eps = torch.arange(2, 257, dtype=torch.float32, device="cuda").reshape(255, 1, 1)
        for model in (grid, reference):
            model[:255, :, :] = fdtd.Object(permittivity=eps)
        self.assertEqual(grid._material_ids.dtype, torch.uint8)
        for model in (grid, reference):
            model[256:257, :, :] = fdtd.Object(permittivity=257)
            model.H[::2, :, :, 1] = 1
            model.step()
        self.assertEqual(grid._material_ids.dtype, torch.int16)
        self.assertTrue(torch.equal(grid.inverse_permittivity_region(...),
                                    reference.inverse_permittivity_region(...)))
        self.assert_fields_equal(grid, reference)

    def test_priority_overlaps_and_restore(self):
        for precision in ("float32", "float64"):
            with self.subTest(precision=precision), tempfile.TemporaryDirectory() as folder:
                fdtd.set_backend("torch.cuda." + precision)
                sim = photfdtd.Grid(17, 13, 11, folder=folder, set_PML=False)
                grid = sim._grid
                reference = fdtd.Grid(grid.shape)
                # Read before registration to force the full mutable path.
                dense = reference.priority
                self.assertIsNone(grid._priority)
                for model in (grid, reference):
                    model[:, 3:10, 1:5] = fdtd.Object(2.25)
                self.assertEqual(grid._priority_mask.shape, (17, 7, 4))
                self.assertEqual(grid._priority_mask.dtype, torch.bool)
                sim.save_simulation()
                restored = photfdtd.Grid.read_simulation(folder)._grid
                self.assertIsNone(restored._priority)
                self.assertEqual(restored._material_ids.shape, (1, 13, 11))
                mask = torch.arange(17, device="cuda", dtype=dense.dtype).reshape(17, 1, 1)
                for model in (restored, reference):
                    model[:, 3:10, 1:5] = fdtd.Object(2.75, priority_matrix=1.0 + 1e-9)
                    model[:, 2:9, 1:6] = fdtd.Object(3.5, priority_matrix=mask)
                    self.assertEqual(model._material_ids.shape, grid.shape)
                    model[3:13, 1:11, 2:6] = fdtd.Object(4.5, priority_matrix=2)
                self.assertEqual(restored._priority_mask.shape, grid.shape)
                self.assertEqual(restored.priority.dtype, dense.dtype)
                self.assertTrue(torch.equal(restored.priority, dense))
                for model in (restored, reference):
                    model.priority[3, 4, 2] = 5.5
                    model[3:7, 1:5, 1:4] = fdtd.Object(6.5, priority_matrix=5)
                self.assertTrue(torch.equal(restored.priority, dense))
                self.assertTrue(torch.equal(restored.inverse_permittivity, reference.inverse_permittivity))
                fdtd.set_backend("numpy")
                cpu = photfdtd.Grid.read_simulation(folder)._grid
                np.testing.assert_array_equal(cpu.priority, grid.priority.cpu().numpy())
                np.testing.assert_array_equal(cpu.inverse_permittivity, grid.inverse_permittivity.cpu().numpy())

    def test_material_broadcast_and_slab_edges(self):
        shape = (17, 13, 11)
        for precision in ("float32", "float64"):
            fdtd.set_backend("torch.cuda." + precision)
            for axis in range(3):
                with self.subTest(precision=precision, axis=axis):
                    indices = [slice(2, -1)] * 3
                    indices[axis] = slice(None)
                    grid = fdtd.Grid(shape)
                    with patch.dict(os.environ, PHOTFDTD_CUDA_MATERIALS="0"):
                        reference = fdtd.Grid(shape)
                    for model in (grid, reference):
                        for dim in range(3):
                            for edge in (slice(0, 2), slice(-2, None)):
                                region = [slice(None)] * 3
                                region[dim] = edge
                                model[tuple(region)] = fdtd.PML()
                        model[tuple(indices)] = fdtd.Object(2.25)
                        model[4, 5, 4] = fdtd.PointSource(period=11, real_EH_unit=False)
                        model[4:5, 2:10, 6:7] = fdtd.LineSource(period=13, real_EH_unit=False)
                        model[2:15, 5:6, 4:5] = fdtd.LineDetector(name="probe")
                        # Exercise PML corners on the first step.
                        model.H[..., 0] = torch.arange(shape[2], device="cuda")
                        model.E[..., 1] = torch.arange(shape[0], device="cuda")[:, None, None]
                    self.assertEqual(grid._material_ids.shape[axis], 1)
                    self.assertTrue(torch.equal(grid.inverse_permittivity_region((1, ..., -1)),
                                                reference.inverse_permittivity[1, ..., -1, :]))
                    for width in (1, 4, 7):
                        if width == 7:
                            for model in (grid, reference):
                                model[2:5, 3:6, 1:7] = fdtd.Object(3.5, priority_matrix=2)
                            self.assertEqual(grid._material_ids.shape, shape)
                        for _ in range(3):
                            with patch.dict(os.environ, PHOTFDTD_CUDA_SLAB=str(width)):
                                grid.step()
                            reference.step()
                            self.assert_fields_equal(grid, reference)
                            self.assertIsNotNone(_cuda._graphs[grid][None][1])
                            for component in ("E", "H"):
                                self.assertTrue(torch.equal(getattr(grid.probe, component)[-1],
                                                            getattr(reference.probe, component)[-1]))
                    self.assertTrue(torch.equal(grid.inverse_permittivity, reference.inverse_permittivity))

    def test_intersecting_mirror_planes_and_probes(self):
        # Include even dimensions with a second staggered center plane, the
        # minimum supported extent, odd dimensions and mixed PEC termination.
        cases = [
            ((4, 5, 6), {"x": 1, "y": -1, "z": 1}, ()),
            ((7, 8, 9), {"x": -1, "y": 1, "z": -1}, ()),
            ((10, 9, 1), {"x": -1}, ("y",)),
            ((9, 6, 8), {"z": 1}, ("x", "y")),
        ]
        for precision in ("float32", "float64"):
            fdtd.set_backend("torch.cuda." + precision)
            for shape, signs, pec in cases:
                with self.subTest(precision=precision, shape=shape):
                    domain = MirrorDomain(shape, signs, pec)
                    coordinates = (list(range(shape[0])), list(range(shape[1])), list(range(shape[2])))
                    for electric in (True, False):
                        field = torch.arange(np.prod(domain.shape) * 3, device="cuda",
                                             dtype=fdtd.backend.float).reshape(*domain.shape, 3)
                        if not electric:
                            field = field.movedim(-1, 0).contiguous().movedim(0, -1)
                        expected = field.clone()
                        with patch.dict(os.environ, PHOTFDTD_CUDA_MIRROR="0"):
                            domain.apply(expected, electric)
                        self.assertTrue(_cuda.mirror(domain, field, electric))
                        torch.testing.assert_close(field, expected, rtol=0, atol=0)
                        for block in (True, False):
                            points = coordinates if block else ([0, 2, -1], [1, -1, 0], [0, -1, 0])
                            vectors = tuple(fdtd.backend.array(v, dtype=fdtd.backend.int)
                                            for v in domain.normalized_coordinates(points))
                            plan = domain.sampling_plan(points, electric, block)
                            reference = domain.gather(expected, plan)
                            result = _cuda.probe(domain, field, electric, vectors, reference.shape)
                            self.assertIsNotNone(result)
                            torch.testing.assert_close(result, reference, rtol=0, atol=0)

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
                        if phase >= 2:
                            os.environ["PHOTFDTD_CUDA_PML"] = "fused"
                        else:
                            os.environ.pop("PHOTFDTD_CUDA_PML", None)
                        grid.run(27, progress_bar=False)
                        for electric in (True, False):
                            signature, graph = _cuda._graphs[grid][electric]
                            self.assertIsNotNone(graph)
                            self.assertEqual(signature[-1], phase in (2, 3))
                        with patch.dict(os.environ, PHOTFDTD_CUDA_GRAPH="0", PHOTFDTD_CUDA_PML="0"):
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
