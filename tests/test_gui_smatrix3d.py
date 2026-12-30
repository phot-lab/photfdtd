"""3D aperture detection and guarded job input without an FDTD allocation."""
from copy import deepcopy
import unittest

from photfdtd.gui import project, smatrix


class VolumeApertures(unittest.TestCase):
    def setUp(self):
        self.c = deepcopy(project.DEFAULT)

    def test_rib_on_a_slab_with_same_refractive_index(self):
        guide = self.c["objects"][0]
        slab = dict(name="Slab",type="box",n=guide["n"],start=[0,0,15],size=[128,72,2])
        self.c["objects"].insert(0,slab)
        spec = smatrix.suggest(self.c)
        self.assertEqual([p["side"] for p in spec["ports"]],["left","right"])
        self.assertGreater(smatrix.validate(self.c,spec)["estimated_mib"],0)

    def test_misaligned_lead_and_clipped_aperture(self):
        spec = smatrix.suggest(self.c)
        broken = deepcopy(spec)
        broken["ports"][0]["z0"] = self.c["objects"][0]["start"][2]
        with self.assertRaises(ValueError):
            smatrix.validate(self.c,broken)
        guide = self.c["objects"][0]
        guide["start"][0] += 1
        guide["size"][0] -= 1
        with self.assertRaisesRegex(ValueError,"uniform 3D lead"):
            smatrix.validate(self.c,spec)

    def test_separate_vertical_channels(self):
        guide = self.c["objects"][0]
        guide["start"][2]=10
        other = deepcopy(guide)
        other["start"][2]=25
        self.c["objects"].append(other)
        spec = smatrix.suggest(self.c)
        self.assertEqual(len(spec["ports"]),4)
        smatrix.validate(self.c,spec)
        spec["ports"][0]["z1"] += 1
        with self.assertRaisesRegex(ValueError,"overlapping"):
            smatrix.validate(self.c,spec)
