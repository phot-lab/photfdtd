"""Long design coordinates, refinement and allocation guards."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from photfdtd.fdtd.mesh import widths_nm
from photfdtd.gui import project
from photfdtd.gui.remesh import remesh


class LongAxis(TestCase):
    def test_axes_and_remesh(self):
        for axis in range(3):
            c=deepcopy(project.DEFAULT)
            c["shape"]=[4,4,4]
            c["shape"][axis]=1200
            c.update(pml=0,objects=[],sources=[dict(name="p",type="point",amplitude=1.,
                polarization="y",wavelength_nm=1550.,waveform="gaussian",position=[2,2,2])])
            c["detectors"]=[dict(name="d",component="Ey",position=[2,2,2])]
            c["detectors"][0]["position"][axis]=1100
            project.validate(c)
            out=remesh(c,20)["config"]
            self.assertEqual(out["shape"][axis],2400)
            self.assertGreater(out["detectors"][0]["position"][axis],2100)

    def test_refine_and_reject_before_width_allocation(self):
        r=dict(axis="x",start_nm=200.,end_nm=3800.,spacing_nm=.5)
        h=widths_nm([4000,4,1],1.,[r],2)[0]
        self.assertGreater(h.size,7200)
        self.assertAlmostEqual(sum(h),4000.)
        self.assertLessEqual(np.maximum(h[1:]/h[:-1],h[:-1]/h[1:]).max(),1.2500001)
        with patch("photfdtd.fdtd.mesh._build_axis",side_effect=AssertionError("premature allocation")):
            with self.assertRaisesRegex(ValueError,"32M"):
                widths_nm([4000,5000,1],1.,[r])
            with self.assertRaisesRegex(ValueError,"RAM"):
                widths_nm([4000,4,1],1.,[r],max_axis_entries=6000)
            with self.assertRaises(ValueError):
                widths_nm([2**40,2**40,1],1.,[])

    def test_grade_a_gap_with_over_1024_intervals(self):
        regions=[dict(axis="x",start_nm=10.,end_nm=20.,spacing_nm=.5),
                 dict(axis="x",start_nm=3020.,end_nm=3030.,spacing_nm=.5)]
        w=widths_nm([3100,3,1],1.,regions)[0]
        self.assertAlmostEqual(w.sum(),3100.)
        self.assertGreater(w.size,3100)
        self.assertLessEqual(np.maximum(w[1:]/w[:-1],w[:-1]/w[1:]).max(),1.2500001)
