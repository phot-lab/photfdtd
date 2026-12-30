"""Racetrack topology, remeshing and signed-wave decomposition."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.ndimage import label

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd.gui import devices, ring
from photfdtd.gui.examples import example
from photfdtd.gui.project import validate
from photfdtd.gui.remesh import remesh


class ResonatorTests(unittest.TestCase):
    def test_geometry_and_remesh(self):
        c = example("ring")
        self.assertEqual(c["sources"][0]["wavelength_nm"], 1552)
        self.assertEqual(c["sources"][0]["waveform"], "gaussian")
        old = example("ring", waveform="continuous")
        self.assertEqual(validate(old)["config"]["sources"][0]["waveform"], "continuous")
        old["sources"][0]["waveform"] = "gaussian"
        self.assertEqual(c, old)
        self.assertEqual(c["optical"], "ring")
        for step in (30, 15):
            model = remesh(c, step)["config"]
            body = model["objects"][0]
            p = body["params"]
            self.assertEqual(p["straight_cells"]*step, 2400)
            self.assertEqual(p["gap_cells"]*step, 90)
            self.assertEqual(p["port_cells"]*step, 450)
            plane = devices.mask_for(body)[:, :, 0] > 0
            np.testing.assert_array_equal(plane, plane[::-1, :])
            np.testing.assert_array_equal(plane, plane[:, ::-1])
            self.assertEqual(label(plane)[1], 3)
            self.assertEqual(label(~plane)[1], 2)
            y = np.flatnonzero(plane[plane.shape[0]//2])
            jumps = (np.diff(y)-1)*step
            np.testing.assert_array_equal(jumps[jumps > 0], [90, 4650, 90])

    def test_preview_ring_extrema_and_exact_cell_coverage(self):
        from photfdtd.gui.project import dumps

        projects = [remesh(example("ring"), dx)["config"] for dx in (30, 15, 23, 40)]
        projects.append(example("ring", straight_nm=0, gap_nm=150))
        for cfg in projects:
            body = cfg["objects"][0]
            p = body["params"]
            length, width, _ = body["size"]
            port = p["port_cells"]
            radius = width/2 - port - p["gap_cells"]
            straight = p.get("straight_cells", 0)
            preview = devices.preview(body)
            dumps(preview)  # server serialization rejects NaN and infinity
            mesh = devices.preview(body, outlines=False)
            self.assertEqual(set(mesh), {"shape", "runs"})
            self.assertEqual(mesh["runs"], preview["runs"])
            labels = np.zeros(mesh["shape"], dtype=np.uint8)
            for x, y, z, count, value in mesh["runs"]:
                labels[x, y, z:z+count] = value
            np.testing.assert_array_equal(labels, devices.mask_for(body))
            self.assertEqual(len(preview["outlines"]), 4)
            raster = np.zeros((length, width), dtype=bool)
            y = np.arange(width) + .5
            for i, polygon in enumerate(preview["outlines"]):
                points = np.asarray(polygon)
                self.assertTrue(np.isfinite(points).all())
                self.assertTrue(np.all((points >= 0) & (points <= [length, width])))
                x, edge = points.T
                if i < 2:
                    self.assertEqual(len(polygon), 4)
                    self.assertEqual((x.min(), x.max()), (0, length))
                    raster |= (edge.min() <= y) & (y < edge.max())
                    continue
                for r in (radius, radius-port, 0):
                    for sign in (-1, 1):
                        self.assertIn(length/2 + sign*(straight/2+r), x)
                self.assertEqual(x.min(), (length-straight)/2 - radius)
                self.assertEqual(x.max(), (length+straight)/2 + radius)
                # Each column center is a vertex on both boundaries.
                # Rebuild the solver's half-open cell-center convention.
                for col in range(length):
                    bounds = edge[x == col+.5]
                    if len(bounds):
                        lo, hi = bounds.min(), bounds.max()
                        if straight and i == 2:
                            raster[col] |= (lo < y) & (y <= hi)
                        else:
                            raster[col] |= (lo <= y) & (y < hi)
            np.testing.assert_array_equal(raster, labels[:, :, 0])

    def test_invalid_monitor_geometry(self):
        c = example("ring", waveform="gaussian")
        validate(c)
        for key, value in (("steps", 10), ("yee_average", False)):
            with self.assertRaises(ValueError):
                validate(dict(c, **{key: value}))
        shifted = deepcopy(c)
        shifted["detectors"][0]["position"][1] += 30
        with self.assertRaises(ValueError):
            validate(shifted)

    def test_mode_directions_and_half_step(self):
        dx = 30e-9
        dt = .99*dx/(np.sqrt(2)*299792458.)
        lam = 1552e-9
        eps = np.full(61, 1.444**2)
        eps[23:38] = 2.8**2
        shape, y = ring.slab_mode(eps, dx, dt, lam, in_plane=True, average=True)
        ang = 2*np.pi*299792458.*dt/lam
        q = np.arange(2*round(20*np.pi/ang))
        e = np.sin(ang*q)[:, None]*shape
        h = np.sin(ang*(q+.5))[:, None]*shape*eps*y
        ports = [np.stack(((f+b)*e, (f-b)*h))
                 for f, b in ((1, .1), (.6, 0), (0, .7), (.05, 0))]
        values, delta = ring.analyze(ports, [eps]*4, dx, dt, [1552], True)
        np.testing.assert_allclose(values[0], [.36, .49, .01, .0025], atol=1e-13)
        self.assertLess(delta.max(), 1.e-13)


if __name__ == "__main__":
    unittest.main()
