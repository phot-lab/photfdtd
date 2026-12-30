"""Port replay and disk-backed detector histories preserve all raw samples."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from photfdtd.gui import _spool, jobs, project, recordings, ring, worker
from photfdtd.gui.examples import example
from photfdtd.gui.remesh import remesh


class PortStorageTests(unittest.TestCase):
    def test_fine_racetrack_budget(self):
        c = remesh(example("ring", waveform="gaussian"), 15)["config"]
        c["backend"] = "torch.cuda.float32"
        info = project.validate(c)
        plan = info["recording"]
        self.assertEqual((plan["sample_count"], plan["window_count"]), (47000, 4))
        self.assertEqual(plan["samples"], 2*47000*4*122)
        self.assertEqual((plan["stored_mib"], plan["temporary_mib"]), (175, 438))
        self.assertTrue(plan["streamed"])
        self.assertEqual(c, info["config"])
        self.assertEqual(project.validate(dict(c, backend="numpy"))["recording"]["stored_mib"], 350)
        self.assertEqual(ring.port_bytes(c, 128 << 20), 512 << 20)
        with self.assertRaisesRegex(ValueError, "512 MiB"):
            ring.port_bytes(c, (128 << 20)+1)
        with TemporaryDirectory() as root, patch.object(jobs, "available_mib", return_value=65536), \
                patch.object(jobs.shutil, "disk_usage", return_value=SimpleNamespace(
                    free=(info["output_mib"]+info["temporary_mib"]+255) << 20)):
            with self.assertRaises(jobs.Busy):
                jobs.Jobs(root).start(c)
            self.assertFalse(list(Path(root).iterdir()))

    def test_spatial_probe_and_port_archive(self):
        for dtype in (np.float32, np.float64):
            for initial in ("Ey", "|H|"):
                with self.subTest(dtype=dtype, initial=initial), TemporaryDirectory() as tmp:
                    self._archive(Path(tmp), dtype, initial)

    def _archive(self, folder, dtype, initial):
        n = 11
        random = np.random.default_rng(193)
        shape = (4, 9, 2, 3)
        grid = SimpleNamespace(E=np.empty(shape, dtype), H=np.empty(shape, dtype),
                               inverse_permittivity=np.ones(shape, dtype))
        grid.inverse_permittivity_region = grid.inverse_permittivity.__getitem__
        det = dict(type="block", component=initial, position=[1,2,0], size=[3,6,2])
        meta = dict(kind="ports", sample_count=8, windows=[[1,2,8], [2,1,6]])
        c = dict(steps=n)
        with ExitStack() as stack:
            owner = (stack, folder, 3)
            probes = [worker._Probe(grid, det, n, lane) for lane in (None, owner)]
            monitors = [recordings.Recorder(c, grid, meta, lane) for lane in (None, owner)]
            for q in range(n):
                grid.E[...] = random.normal(size=shape)
                grid.H[...] = random.normal(size=shape)
                for probe in probes + monitors:
                    probe.sample(q)
            arrays = [r.finish("sample") for r in monitors]
            for probe, out in zip(probes, arrays):
                out["records"] = np.empty((8, n), dtype=dtype)
                probe.finish(0, out["records"], out)
            for key in ("port_0", "port_1"):
                np.testing.assert_array_equal(arrays[0][key][1,2:6],
                                              arrays[1][key][:,2:][1,:4])
            path = folder / "result.npz"
            _spool.save(path, **arrays[1])
        self.assertEqual(list(folder.iterdir()), [path])
        with np.load(path, allow_pickle=False) as archive:
            self.assertEqual(set(archive.files), set(arrays[0]))
            for key, expected in arrays[0].items():
                self.assertEqual(expected.dtype, archive[key].dtype)
                np.testing.assert_array_equal(expected, archive[key], err_msg=key)

    def test_chunked_projection(self):
        n = 4201
        dt, dx = 7e-17, 30e-9
        w = np.linspace(1500, 1600, 4)*1e-9
        omega = 2*np.pi*299792458*dt/w
        phase = ring._phase(n, omega, False)
        eps = np.full(61, 1.444**2)
        eps[23:38] = 2.8**2
        data = np.random.default_rng(17).normal(size=(2, n, len(eps)))
        # Independent full-record calculation before temporal chunking.
        pairs = [ring.slab_mode(eps, dx, dt, wl, in_plane=True, average=True) for wl in w]
        modes = np.column_stack([v for v, _ in pairs])
        modes /= np.sqrt(np.sum(modes**2*eps[:, None], axis=0))
        y = np.array([v for _, v in pairs])
        e = np.sum(data[0] @ (eps[:, None]*modes)*phase, axis=0)
        h = np.sum(data[1] @ modes*phase, axis=0)*np.exp(-.5j*omega)/y
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            buffer = _spool.Buffer((stack, tmp, 251), data, n, (len(eps),), channels=2)
            for q in range(n):
                buffer.push(q, *data[:, q])
            result = ring._project(_spool.Port(buffer), eps, dx, dt, w, phase, omega)
        np.testing.assert_allclose(result, [y*dx/8*abs(e+h)**2, y*dx/8*abs(e-h)**2],
                                   rtol=1e-11, atol=1e-16)
