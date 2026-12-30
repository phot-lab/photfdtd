"""Geometry, acquisition and export contracts for independently built 3D examples."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd.gui import devices, examples, project


def model(kind, dimension):
    factory = examples.control if kind in examples.CONTROLS else examples.example
    c = factory(kind, capture=True, dimension=dimension)
    return project.validate(c)["config"]


class DimensionExamples(unittest.TestCase):
    def test_gaussian_plane_matches_field_device(self):
        from photfdtd import fdtd
        from photfdtd.gui.worker import host
        backends = ["numpy"]
        if os.environ.get("PHOTFDTD_TEST_CUDA") == "1":
            backends.extend(["torch.cuda.float32", "torch.cuda.float64"])
        self.addCleanup(fdtd.set_backend, "numpy")
        for backend in backends:
            with self.subTest(backend=backend):
                fdtd.set_backend(backend)
                grid = fdtd.Grid((9, 9, 11), grid_spacing=50e-9)
                source = fdtd.PlaneSource(period=1550e-9/fdtd.c, waveform="gaussian",
                                          polarization="y", real_EH_unit=False)
                grid[3:4, 1:8, 1:10] = source
                self.assertEqual(source.profile.dtype, grid.E.dtype)
                if backend.startswith("torch"):
                    self.assertEqual(source.profile.device, grid.E.device)
                envelope = host(source.profile)[0]
                u = np.linspace(-2., 2., 7)
                v = np.linspace(-2., 2., 9)
                expected = np.exp(-.5*(u[:, None]**2+v**2))
                np.testing.assert_allclose(envelope/envelope.max(), expected, rtol=1.e-6)

    def test_originals_and_explicit_dimensions(self):
        for kind in sorted(examples.QUALIFIED | examples.CONTROLS):
            with self.subTest(kind=kind):
                dims = examples.dimensions(kind)
                self.assertEqual(model(kind, None), model(kind, dims[0]))
                if kind in {"circle", "fiber", "ellipsoid", "cone"}:
                    self.assertEqual(dims, [3])
                    with self.assertRaises(ValueError):
                        model(kind, 2)
                else:
                    self.assertEqual(dims, [2, 3])
                for dimension in dims:
                    c = model(kind, dimension)
                    self.assertEqual(sum(n > 1 for n in c["shape"]), dimension)
                    self.assertNotIn("pml_model", c)
                    self.assertEqual(c["schema_version"], 2)

    def test_independent_ports_and_transverse_symmetry(self):
        for kind in ("waveguide", "sbend", "ysplitter", "mmi", "arc", "mzi", "taper",
                     "ring", "directional_coupler", "phc_w1", "phc_w0"):
            with self.subTest(kind=kind):
                c = model(kind, 3)
                src, p = c["sources"][0], c["pml"]
                self.assertEqual((src["type"], src["profile"], src["polarization"]),
                                 ("plane", "mode", "y"))
                self.assertNotIn("direction", src)
                self.assertNotIn("capture", c)
                self.assertNotIn("optical", c)
                self.assertTrue(c["yee_average"])
                self.assertEqual(c["background_n"], 1.444)
                body = c["objects"][0]
                self.assertEqual(body["n"], 3.476)
                self.assertEqual(devices.preview(body, outlines=False)["shape"], body["size"])
                first = [o for o in c["objects"] if o["start"][0] == 0][0]
                self.assertEqual(first["size"][1:], [11, 6])
                self.assertGreater(first["size"][0], src["position"][0]+1)
                for a in (1, 2):
                    start, end = src["position"][a], src["position"][a] + src["size"][a]
                    self.assertGreaterEqual(start, p)
                    self.assertLessEqual(end, c["shape"][a]-p)
                    self.assertLess(start, first["start"][a])
                    self.assertGreater(end, first["start"][a]+first["size"][a])
                if kind == "waveguide":
                    continue
                slab = devices.mask_for(body)
                np.testing.assert_array_equal(slab[:, :, 0], slab[:, :, -1])
                if kind in ("ysplitter", "mmi", "directional_coupler", "mzi", "ring"):
                    np.testing.assert_array_equal(slab, slab[:, ::-1, :])
                # Attach each uniform guide to the exact discretized facet,
                # including the orthogonal output of a quarter-circle bend.
                x, y, _ = body["start"]
                left = np.zeros(slab.shape[1:], np.uint8)
                right = np.zeros_like(left)
                bottom = np.zeros((slab.shape[0], slab.shape[2]), np.uint8)
                for guide in c["objects"][1:]:
                    a, b, z = guide["start"]
                    length, width, height = guide["size"]
                    self.assertEqual((z, height), (body["start"][2], body["size"][2]))
                    if guide["name"] == "Phase section":
                        self.assertTrue(slab[a-x:a-x+length,b-y:b-y+width].all())
                    elif a == 0:
                        self.assertEqual(length, x)
                        left[b-y:b-y+width] = 1
                    elif b == 0:
                        self.assertEqual(width, y)
                        bottom[a-x:a-x+length] = 1
                    else:
                        self.assertEqual(a, x+slab.shape[0])
                        right[b-y:b-y+width] = 1
                np.testing.assert_array_equal(slab[0], left)
                if kind == "arc":
                    np.testing.assert_array_equal(slab[:, 0], bottom)
                else:
                    np.testing.assert_array_equal(slab[-1], right)

    def test_racetrack_taps_and_phc_control(self):
        ring = model("ring", 3)
        body = ring["objects"][0]
        self.assertEqual(ring["sources"][0]["waveform"], "gaussian")
        self.assertEqual([d["name"] for d in ring["detectors"][:2]], ["Through", "Drop"])
        mask = devices.mask_for(body)
        self.assertEqual(len(ring["detectors"]), 5)
        length, width, _ = body["size"]
        p = body["params"]
        r = width/2 - 1.5*p["port_cells"] - p["gap_cells"]
        for tap in ring["detectors"][2:]:
            local = np.subtract(tap["position"], body["start"])
            self.assertEqual(mask[tuple(local)], 1)
            a = max(0., abs(local[0]+.5-length/2)-p["straight_cells"]/2)
            self.assertLessEqual(abs(np.hypot(a, local[1]+.5-width/2)-r), .5)
        w1, w0 = (model(kind, 3) for kind in ("phc_w1", "phc_w0"))
        for k in ("shape", "spacing_nm", "pml", "sources", "detectors", "steps"):
            self.assertEqual(w1[k], w0[k])
        a, b = (devices.mask_for(c["objects"][0]) for c in (w1, w0))
        change = a != b
        self.assertTrue(change.any())
        np.testing.assert_array_equal(change[:, :, 0], change[:, :, -1])
        self.assertTrue(a[:, a.shape[1]//2].all())
        self.assertFalse(b[:, b.shape[1]//2].all())

    def test_illumination_and_observation(self):
        for kind in ("tff", "grating", "fwg", "box"):
            c = model(kind, 3)
            src, sample = c["sources"][0], c["objects"][0]
            self.assertEqual(src["type"], "plane")
            if kind in ("tff", "grating"):
                self.assertEqual(c["optical"], kind)
                self.assertEqual(src["profile"], "plane")
                self.assertEqual(src["size"][1:], c["shape"][1:])
                for obj in c["objects"]:
                    self.assertEqual(obj["size"][1:], c["shape"][1:])
            else:
                self.assertNotIn("optical", c)
                self.assertEqual(src["profile"], "gaussian")
                self.assertLess(sample["size"][2], c["shape"][2]-2*c["pml"])
                if kind == "fwg":
                    exit_x = sample["start"][0] + sample["size"][0]
                    for profile in c["detectors"][:2]:
                        self.assertEqual(profile["position"][0]-exit_x, sample["params"]["focal_cells"])

    def test_paired_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)/"paired.zip"
            count = examples.export_projects(target, include_experimental=True, capture=True,
                                             all_dimensions=True)
            with ZipFile(target) as archive:
                self.assertEqual(count, len(archive.namelist()))
                for kind in examples.QUALIFIED | examples.CONTROLS:
                    for i, dim in enumerate(examples.dimensions(kind)):
                        key = kind + ("_3d" if i else "") + ".json"
                        self.assertEqual(json.loads(archive.read(key)), model(kind, dim))


if __name__ == "__main__":
    unittest.main()
