"""Cross-check the GUI previews against the materials advanced by the solver."""
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd import fdtd
from photfdtd.gui import devices, materials
from photfdtd.gui.project import DEFAULT, FIELD_COMPONENTS, load, validate, save
from photfdtd.gui.plots import _chart_data, export_data, select_channel
from photfdtd.gui.worker import setup, solve


def scene():
    return dict(DEFAULT, shape=[46, 36, 26], steps=18, pml=2, background_n=1.,
                objects=[], sources=[dict(name="S1", type="point", position=[11, 14, 10],
                                          polarization="z", wavelength_nm=1550,
                                          amplitude=1, waveform="continuous")],
                detectors=[dict(name="D", position=[12, 14, 10], component="Ez")])


class Components(unittest.TestCase):
    def test_native_devices_and_preview_cells(self):
        self.assertEqual(len(devices.DEVICES), len(devices.BY_TYPE))
        self.assertIn("phc_waveguide", devices.BY_TYPE)
        self.assertEqual(validate(DEFAULT)["config"], DEFAULT)
        legacy = dict(DEFAULT, sources=scene()["sources"],
                      objects=[dict(name="芯", type="waveguide", start=[0,30,17],
                                    size=[128,12,6], n=3.476)])
        self.assertEqual(validate(legacy)["config"], legacy)
        for i, d in enumerate(devices.DEVICES):
            with self.subTest(device=d["type"]):
                model = scene()
                obj = dict(name=d["type"], type=d["type"], axis="xyz"[i % 3],
                           n=2.4, start=[3, 3, 2], size=[40, 30, 22])
                if d["type"] == "hc_arf":
                    model["shape"] = [64, 36, 64]
                    obj.update(axis="y", size=[57, 30, 57])
                model["objects"] = [obj]
                normalized = validate(model)["config"]
                preview = devices.preview(obj)
                tags = np.zeros(obj["size"], dtype=np.uint8)
                for x, y, z, count, tag in preview["runs"]:
                    tags[x, y, z:z+count] = tag
                self.assertTrue((tags == 1).any())
                if d["secondary"]:
                    self.assertTrue((tags == 2).any())
                grid = setup(normalized)
                region = tuple(slice(a, a+n) for a, n in zip(obj["start"], obj["size"]))
                values = grid.inverse_permittivity[region + (0,)]
                expected = np.asarray([1., 1/2.4**2, 1/1.46**2])[tags]
                np.testing.assert_allclose(values, expected, atol=1e-12, rtol=1e-12)
                for _ in range(4):
                    grid.step()
                self.assertGreater(np.max(np.abs(grid.H)), 0)
                self.assertTrue(np.isfinite(grid.E).all())
                del grid
        gc.collect()

    def test_preview_uses_same_cells_on_large_grid(self):
        obj = dict(name="b", type="ring", axis="x", size=[101, 75, 45])
        full = devices.mask_for(obj)
        reduced = devices.mask_for(obj, preview=True)
        indices = [(2 * np.arange(m) + 1) * n // (2*m) for n, m in zip(full.shape, reduced.shape)]
        np.testing.assert_array_equal(reduced, full[np.ix_(*indices)])

    def test_current_uses_both_planes_once(self):
        grid = setup(scene())
        probe = fdtd.CurrentDetector()
        probe.grid = grid
        grid.H[3, 3, 3, 1] = 4
        grid.H[3, 3, 2, 1] = 2
        self.assertAlmostEqual(probe.single_point_current(3, 3, 3) / grid.grid_spacing, 3)

    def test_default_channel_and_legacy_data(self):
        model = scene()
        del model["detectors"][0]["component"]
        model["sources"][0]["polarization"] = "y"
        c = validate(model)["config"]
        self.assertEqual(c["detectors"][0]["component"], "Ey")
        legacy = dict(config=c, traces=np.ones((1, c["steps"])), dt_s=1.e-15)
        self.assertIn(b"Ey", export_data(legacy, "csv", "trace"))
        with self.assertRaises(ValueError):
            export_data(legacy, "csv", "trace", "Hz")
        model["detectors"][0]["component"] = "I"
        with self.assertRaises(ValueError):
            validate(model)

    def check_channels(self, root, data):
        path = root / "result.npz"
        manifest = load(root / "result.json")
        channels = data["probe_traces"]
        self.assertEqual(tuple(data["probe_components"]), FIELD_COMPONENTS)
        self.assertEqual(channels.shape, (4, 8, manifest["steps"]))
        for i, det in enumerate(manifest["detectors"]):
            actual = list(FIELD_COMPONENTS) + (["I"] if i == 3 else [])
            self.assertEqual(det["components"], actual)
            pos = tuple(det["position"])
            for j, label in enumerate(actual):
                samples = channels[i, j] if j < 8 else data["probe_current_3"]
                trace = _chart_data(path, "trace", label, "xy", None, i)
                np.testing.assert_array_equal(trace["y"], samples)
                self.assertAlmostEqual(trace["x"][0], 0. if "E" in label else data["dt_s"]*5.e14)
                if j < 6 and i in (0, 3):
                    self.assertEqual(samples[-1], data[label[0]][pos + (j % 3,)])
            if i in (1, 2):
                for k in range(2):
                    raw = np.stack([data[det["raw_keys"][key]]
                                    for key in FIELD_COMPONENTS[3*k:3*k+3]])
                    np.testing.assert_allclose(raw.mean((1, 2, 3)), channels[i, 3*k:3*k+3],
                                               atol=1e-7, rtol=1e-5)
                    np.testing.assert_allclose(np.linalg.norm(raw, axis=0).mean((0, 1, 2)),
                                               channels[i, 6+k], atol=1e-7, rtol=1e-5)
        selected = select_channel(path, manifest, 3, "|H|")["detectors"][3]
        self.assertEqual(selected["component"], "|H|")
        np.testing.assert_array_equal(selected["values"], channels[3, 7])
        np.testing.assert_array_equal(data["probe_current_3"], data["traces"][3])

    def test_sources_and_raw_spatial_traces(self):
        model = scene()
        model["objects"] = [dict(name="Ring", type="ring", axis="x", n=2,
                                 material="Si", start=[5, 4, 7], size=[35, 26, 6])]
        model["sources"] = [
            *model["sources"],
            dict(model["sources"][0], name="L", position=[12, 8, 9], type="line",
                 size=[1, 8, 1], profile="gaussian"),
            dict(model["sources"][0], name="Plane", position=[14, 10, 7], type="plane",
                 size=[1, 12, 9], waveform="gaussian"),
            dict(model["sources"][0], name="V", position=[13, 14, 10], type="soft",
                 amplitude=1e-8, samples=[0, 1, 0, -1]),
        ]
        model["detectors"] += [
            dict(name="L", type="line", position=[14, 11, 10], size=[1, 7, 1], component="Ez"),
            dict(name="B", type="block", position=[15, 12, 10], size=[3, 4, 5], component="Hy"),
            dict(name="I", type="current", position=[13, 14, 10], component="I"),
        ]
        model = validate(model)["config"]
        backends = ["numpy"]
        if os.environ.get("PHOTFDTD_TEST_CUDA") == "1":
            backends += ["torch.float32", "torch.float64", "torch.cuda.float32", "torch.cuda.float64"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for backend in backends:
                with self.subTest(backend=backend):
                    model["backend"] = backend
                    save(root / "config.json", model)
                    solve(root)
                    with np.load(root / "result.npz", allow_pickle=False) as data:
                        self.check_channels(root, data)
                        self.assertEqual(json.loads(data["config"].item()), model)
                        traces = data["traces"]
                        self.assertTrue(np.all(np.max(np.abs(traces), axis=1) > 0))
                        for i in (1, 2):
                            raw = data[f"probe_{i}"]
                            self.assertEqual(raw.shape, (*model["detectors"][i]["size"], model["steps"]))
                            np.testing.assert_allclose(raw.mean((0, 1, 2)), traces[i], atol=1e-7)
                        if backend == "numpy":
                            reference = traces
                        else:
                            scale = np.max(np.abs(reference), axis=1)[:, None]
                            np.testing.assert_allclose(traces / scale, reference / scale, atol=1e-5)
                    fdtd.set_backend("numpy")
                    gc.collect()

    def test_rejects_invalid_excitation(self):
        for attributes in [dict(type="plane", size=[3, 4, 1]), dict(type="soft", samples=[]),
                           dict(type="line", size=[1, 1, 1]), dict(size=[512, 2, 2])]:
            c = scene()
            c["sources"][0].update(attributes)
            with self.assertRaises(ValueError):
                validate(c)


if __name__ == "__main__":
    unittest.main()
