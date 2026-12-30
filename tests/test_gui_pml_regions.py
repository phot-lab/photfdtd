"""All physical source and probe samples must remain outside every PML."""
from itertools import permutations
from pathlib import Path
import sys
import unittest

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd.gui.devices import BY_TYPE
from photfdtd.gui.examples import example
from photfdtd.gui.project import DEFAULT, validate


def model(key, kind, shape, pml, pos, size, **params):
    source = dict(name="S1", type="point", position=[n // 2 for n in shape],
                  polarization="z", wavelength_nm=1550, amplitude=1., waveform="continuous")
    cfg = dict(DEFAULT, shape=shape, pml=pml, objects=[], sources=[source],
               detectors=[], steps=16)
    item = source if key == "sources" else dict(name="D", component="Ez")
    cfg[key] = [dict(item, type=kind, position=pos, size=size, **params)]
    return cfg


class PMLRegions(unittest.TestCase):
    def test_all_presets_including_half_cells(self):
        for cfg in [DEFAULT] + [example(k) for k in BY_TYPE]:
            validate(cfg)
            wall = cfg["pml"]
            for obj in cfg["sources"] + cfg["detectors"]:
                size = obj.get("size", [1, 1, 1])
                for axis, n in enumerate(cfg["shape"]):
                    with self.subTest(project=cfg["name"], name=obj["name"], axis=axis):
                        low = obj["position"][axis]
                        high = low + size[axis] - 1
                        if n == 1:
                            self.assertEqual((low, high), (0, 0))
                            continue
                        if obj.get("type") in ("current", "soft"):
                            low -= 1
                        if (obj.get("profile") == "mode" and size[axis] == 1
                                and (obj.get("direction") or obj.get("type") == "plane")):
                            low -= 1
                            high += 1
                        # Integer and positive half-grid positions on the Yee
                        # lattice. The first high-side PML index is n - wall.
                        if axis == 1 and cfg.get("optical") in ("tff", "grating"):
                            self.assertGreaterEqual(low, 0)
                            self.assertLess(high, n)
                            continue
                        self.assertGreaterEqual(2 * low, 2 * wall)
                        self.assertLess(2 * high + 1, 2 * (n - wall))

    def test_regular_full_extents(self):
        shape = [40, 36, 28]
        cases = [
            ("sources", "point", [1, 1, 1]),
            ("sources", "line", [1, 9, 1]),
            ("sources", "plane", [1, 9, 7]),
            ("detectors", "point", [1, 1, 1]),
            ("detectors", "line", [9, 1, 1]),
            ("detectors", "block", [7, 5, 3]),
        ]
        for key, kind, size in cases:
            for wall in (0, 4):
                for axis, n in enumerate(shape):
                    pos = [9, 9, 9]
                    upstream = int(kind == "plane" and size[axis] == 1)
                    for side, delta in ((wall+upstream, -1), (n-wall-size[axis], 1)):
                        with self.subTest(key=key, kind=kind, wall=wall, axis=axis, side=side):
                            pos[axis] = side
                            validate(model(key, kind, shape, wall, pos, size))
                            pos[axis] += delta
                            with self.assertRaises(ValueError):
                                validate(model(key, kind, shape, wall, pos, size))

    def test_reject_single_cell_pml(self):
        with self.assertRaisesRegex(ValueError, "PML"):
            validate(dict(DEFAULT, pml=1))

    def test_soft_and_current_use_preceding_cells(self):
        for key, kind, options in (("detectors", "current", dict(component="I")),
                                   ("sources", "soft", dict(samples=[1.]))):
            for shape in ([40, 36, 28], [40, 36, 1], [40, 1, 28], [1, 36, 28]):
                for wall in (0, 4):
                    pos = [0 if n == 1 else wall+1 for n in shape]
                    size = [1, 1, 1]
                    validate(model(key, kind, shape, wall, pos, size, **options))
                    for axis, n in enumerate(shape):
                        if n == 1:
                            continue
                        with self.subTest(kind=kind, axis=axis, wall=wall, shape=shape):
                            invalid = list(pos)
                            invalid[axis] -= 1
                            with self.assertRaises(ValueError):
                                validate(model(key, kind, shape, wall, invalid, size, **options))

    def test_modal_planes_and_lines(self):
        for a, t, b in permutations(range(3)):
            for kind, direction in (("line", 1), ("line", -1), ("plane", None)):
                shape, size, options = [36, 36, 36], [7, 7, 7], dict(profile="mode", polarization="xyz"[t])
                size[a] = 1
                if kind == "line":
                    shape[b] = size[b] = 1
                    options["direction"] = direction
                for wall in (0, 4):
                    pos = [wall if n > 1 else 0 for n in shape]
                    for side, delta in ((wall+1, -1), (shape[a]-wall-2, 1)):
                        with self.subTest(kind=kind, axis=a, wall=wall, side=side, direction=direction):
                            pos[a] = side
                            validate(model("sources", kind, shape, wall, pos, size, **options))
                            pos[a] += delta
                            with self.assertRaises(ValueError):
                                validate(model("sources", kind, shape, wall, pos, size, **options))
                    pos[a], pos[t] = 10, shape[t] - wall - size[t] + 1
                    with self.assertRaises(ValueError):
                        validate(model("sources", kind, shape, wall, pos, size, **options))


if __name__ == "__main__":
    unittest.main()
