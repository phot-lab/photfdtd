"""Check Yee staggering, axis permutations and physical source restrictions."""
from itertools import permutations
from pathlib import Path
import sys
import unittest

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd import fdtd
from photfdtd.gui.devices import BY_TYPE
from photfdtd.gui.examples import example
from photfdtd.gui.project import validate
from photfdtd.gui.worker import setup, slab_mode


def port(a, t, polarization):
    c = example("waveguide")
    shape = [1, 1, 1]
    shape[a], shape[t] = 32, 41
    c.update(shape=shape, steps=12, spacing_nm=40, pml=0, detectors=[])
    start, size = [0, 0, 0], list(shape)
    start[t], size[t] = 16, 9
    c["objects"][0].update(start=start, size=size)
    position, line = [0, 0, 0], [1, 1, 1]
    position[a], position[t], line[t] = 7, 2, 37
    c["sources"][0].update(position=position, size=line, waveform="continuous",
                           polarization="xyz"[polarization])
    return c


class YeeModes(unittest.TestCase):
    def test_weighted_magnetic_equation(self):
        # Deliberately asymmetric claddings expose a reversed Yee stagger.
        eps = np.r_[np.full(18, 1.42**2), np.full(15, 2.8**2), np.full(18, 1.50**2)]
        dx, wavelength = 30e-9, 1550e-9
        dt = .99 * dx / (np.sqrt(2.) * fdtd.c)
        k = 2 * dx / (fdtd.c*dt) * np.sin(np.pi * fdtd.c*dt / wavelength)
        e, y = slab_mode(eps, dx, dt, wavelength, in_plane=True)
        h = e * eps
        flux = np.diff(np.pad(h, 1)) / np.r_[eps, eps[-1]]
        action = np.diff(flux) + k*k*h
        b2 = e @ action / (e @ e)
        np.testing.assert_allclose(action, b2 * e, atol=2e-14)
        self.assertGreater(b2, k*k*eps[-1])
        self.assertAlmostEqual(y, k * np.sqrt(1/b2 - .25), places=12)
        self.assertAlmostEqual(np.max(e), 1.)
        with self.assertRaises(ValueError):
            slab_mode(np.ones(51), dx, dt, wavelength, in_plane=True)
        with self.assertRaises(ValueError):
            slab_mode(eps + .01j, dx, dt, wavelength, in_plane=True)

    def test_shared_edge_permittivity(self):
        model = port(0, 1, 1)
        model["yee_average"] = True
        g = setup(validate(model)["config"])
        eps = 1. / g.inverse_permittivity[7, :, 0]
        self.assertAlmostEqual(eps[16, 0], .5 * (2.8**2 + 1.444**2))
        self.assertAlmostEqual(eps[16, 1], 2.8**2)
        dx, dt = g.grid_spacing, g.time_step
        e, _, b = slab_mode(eps[2:39, 1], dx, dt, 1550e-9, in_plane=True,
                            average=True, return_b=True)
        k = 2 * dx / (fdtd.c*dt) * np.sin(np.pi * fdtd.c*dt / 1550e-9)
        h = e * eps[2:39, 1]
        flux = np.diff(np.pad(h, 1)) / eps[2:40, 0]
        np.testing.assert_allclose(np.diff(flux) + k*k*h, b*b*e, atol=2e-14)
        np.testing.assert_allclose(e, e[::-1], atol=3e-13)
        model["objects"][0]["k"] = .01
        with self.assertRaisesRegex(ValueError, "lossless"):
            validate(model)

    def test_degenerate_vector_polarizations(self):
        from photfdtd.gui._vector_port import vector_mode
        from photfdtd.gui.worker import _average_interfaces
        from types import SimpleNamespace

        dx = 60e-9
        dt = .99 * dx / (np.sqrt(3.) * fdtd.c)
        for n in (26, 27):
            y, z = np.indices((n, n)) - (n-1) / 2
            eps = np.where(y*y + z*z < 36, 2.1**2, 1.444**2)
            inverse = np.broadcast_to(1. / eps[..., None], (3, n, n, 3)).copy()
            _average_interfaces(SimpleNamespace(shape=inverse.shape[:3], inverse_permittivity=inverse))
            edge = np.take(1. / inverse[1], [1, 2, 0], axis=2)
            np.testing.assert_allclose(edge[1:, 1:, 2],
                (eps[1:, 1:] + eps[:-1, 1:] + eps[1:, :-1] + eps[:-1, :-1]) / 4.)
            b = []
            for preferred in (0, 1):
                e, h, beta = vector_mode(edge, dx, dt, 1550e-9, preferred)
                b.append(beta)
                norm2 = np.sum(np.abs(e)**2, axis=(0, 1))
                self.assertGreater(norm2[preferred] / sum(norm2[:2]), .95)
                self.assertGreater(norm2[2], 0.)
                self.assertGreater(np.min(np.max(np.abs(h), axis=(0, 1))), 0.)
            self.assertAlmostEqual(*b, places=10)

    def test_all_coordinate_planes(self):
        for in_plane in (True, False):
            reference = None
            for a, t, b in permutations(range(3)):
                pol = t if in_plane else b
                with self.subTest(a=a, t=t, pol=pol):
                    g = setup(validate(port(a, t, pol))["config"])
                    for _ in range(12):
                        g.step()
                    field = g.E[..., pol].transpose(a, t, b)
                    if reference is None:
                        reference = field.copy()
                    np.testing.assert_allclose(field, reference, atol=1e-13)
                    self.assertGreater(np.max(np.abs(field)), 0)
                    if in_plane:
                        self.assertGreater(np.max(np.abs(g.E[..., a])), 0)
                        self.assertGreater(np.max(np.abs(g.H[..., b])), 0)
                        self.assertFalse(g.E[..., b].any())
                    else:
                        self.assertGreater(np.max(np.abs(g.H[..., t])), 0)
                        self.assertFalse(g.H[..., b].any())

    def test_no_false_port(self):
        with self.assertRaises(ValueError):
            validate(port(0, 1, 0))
        model = port(0, 1, 1)
        model["shape"][2] = 3
        with self.assertRaises(ValueError):
            validate(model)
        model = port(0, 1, 1)
        model["objects"][0]["k"] = .05
        with self.assertRaisesRegex(ValueError, "lossless"):
            setup(validate(model)["config"])

    def test_directional_yee_source(self):
        for polarization in (1, 2):
            fields = []
            for direction, x in ((1, 55), (-1, 56)):
                c = port(0, 1, polarization)
                c["shape"][0] = c["objects"][0]["size"][0] = 112
                c["sources"][0]["direction"] = direction
                c["sources"][0]["position"][0] = x
                g = setup(validate(c)["config"])
                for _ in range(45):
                    g.step()
                fields.append(g.E[:, :, 0, polarization].copy())
            np.testing.assert_allclose(fields[0], fields[1][::-1], atol=2e-12)
            self.assertLess(np.linalg.norm(fields[0][:55]), .25 * np.linalg.norm(fields[0][55:]))
        legacy = port(0, 1, 1)
        del legacy["sources"][0]["direction"]
        setup(validate(legacy)["config"])
        legacy["sources"][0].update(profile="gaussian", direction=1)
        with self.assertRaises(ValueError):
            validate(legacy)

    def test_vector_plane(self):
        c = example("waveguide")
        c.update(shape=[22, 43, 37], steps=8, pml=2, spacing_nm=40, detectors=[])
        c["objects"][0].update(start=[0, 15, 15], size=[22, 13, 7], n=3.4757)
        source = c["sources"][0]
        source.pop("direction")
        source.update(type="plane", position=[6, 3, 3], size=[1, 37, 31],
                      waveform="continuous", polarization="y")
        grid = setup(validate(c)["config"])
        self.assertEqual({s.polarization for s in grid.sources}, {"y", "z"})
        for component in grid.sources:
            self.assertAlmostEqual(component.period * grid.time_step * fdtd.c * 1e9, 1550.)
        for _ in range(8):
            grid.step()
        for field in (grid.E, grid.H):
            self.assertTrue(np.all(np.max(np.abs(field), axis=(0, 1, 2)) > 0))
        source["position"][0] = 2
        with self.assertRaises(ValueError):
            validate(c)
        source["position"][0] = 6
        c["objects"][0]["size"][0] = 7
        with self.assertRaisesRegex(ValueError, "uniform"):
            setup(validate(c)["config"])
        c["objects"][0]["size"][0] = 22
        c["objects"][0]["k"] = .03
        with self.assertRaisesRegex(ValueError, "lossless"):
            setup(validate(c)["config"])

    def test_project_polarizations(self):
        for kind in BY_TYPE:
            model = example(kind)
            source = model["sources"][0]
            self.assertEqual(source["polarization"], "y")
            beam = kind in {"box", "tff", "grating", "fwg", "hexagonal_pc", "hc_arf"}
            self.assertEqual(source["profile"], "plane" if kind in {"tff","grating"}
                             else "gaussian" if beam else "mode")
            if not beam and source["type"] == "line":
                self.assertEqual(source["direction"], 1)
            pol = "xyz".index(source["polarization"])
            if source["type"] == "plane":
                self.assertGreater(source["size"][pol], 1)
            for detector in model["detectors"]:
                self.assertEqual(detector["component"], "Ex" if kind == "arc" else "Ey")
        current = example("sbend")["sources"][0]
        self.assertEqual((current["direction"], current["waveform"]), (1, "continuous"))
        legacy = example("sbend", polarization="z", waveform="gaussian")
        self.assertEqual(legacy["sources"][0]["waveform"], "gaussian")
        self.assertEqual(legacy["sources"][0]["polarization"], "z")
        self.assertEqual(legacy["detectors"][0]["component"], "Ez")


if __name__ == "__main__":
    unittest.main()
