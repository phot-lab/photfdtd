"""Local coordinate and grid-unit regressions without time stepping."""
from types import SimpleNamespace
import unittest

import numpy as np

from photfdtd import Grid, Waveguide, Fiber, Cone, Ellipsoid, Grating, Hexagonal_PC
from photfdtd.fiber import Circle


def grid(dz=20e-9):
    g = Grid.__new__(Grid)
    g._grid_xlength = g._grid_ylength = g._grid_zlength = 64
    g.background_index = 1.
    g._grid = SimpleNamespace(grid_spacing=20e-9, grid_spacing_x=20e-9,
                              grid_spacing_y=20e-9, grid_spacing_z=dz)
    return g


class Geometry(unittest.TestCase):
    def test_extrusions_and_layers(self):
        for i, axis in enumerate("xyz"):
            kw = dict(length=5, axis=axis, grid=grid(), refractive_index=1.8)
            for component, radii in ((Circle(radius=4, **kw), [49]*5),
                                     (Cone(radius_lower=2, radius_upper=4, **kw), [13,21,29,37,49]),
                                     (Ellipsoid(a=4, b=2, **kw), [25]*5)):
                volume = np.moveaxis(component.permittivity, i, 0)
                self.assertEqual(volume.shape[0], 5)
                np.testing.assert_array_equal(np.sum(volume>1, axis=(1,2)), radii)
        fiber = Fiber(radius=[2,4,6], refractive_index=[1.7,1.6,1.5], grid=grid(), length=5)
        self.assertEqual([x.radius for x in fiber._internal_objects], [2,4,6])

    def test_dimensions(self):
        g = grid(40e-9)
        obj = Waveguide(xlength=120e-9, ylength=40e-9, zlength=400e-9, grid=g, refractive_index=1.6)
        obj.rotate_Y(90)
        self.assertEqual(obj.permittivity.shape, (20,2,3))
        np.testing.assert_allclose(obj.permittivity, 1.6**2)
        cylinder = Circle(length=200e-9, z=400e-9, radius=80e-9, grid=g, axis="y", refractive_index=1.8)
        self.assertEqual(cylinder.z_center, 10)
        self.assertEqual(cylinder.permittivity.shape, (9,10,5))
        pc = Hexagonal_PC(n_side=3, H_number=1, zlength=200e-9, a=120e-9, radius=40e-9, grid=g)
        self.assertEqual(len(pc._internal_objects), 18)
        self.assertEqual(pc.zlength, 5)

    def test_odd_widths_and_entrance_origin(self):
        from photfdtd import Taper, Sbend
        for width in (1, 3, 4, 5):
            params = dict(xlength=12, ylength=1, zlength=20, x=30, y=30, z=30,
                          width=width, grid=grid(40e-9))
            taper = Taper(**params)
            widths = (taper.permittivity[:,0] > 1).sum(0)
            self.assertEqual((widths[0], widths[-1]), (width, 12))
            for direction in (-1, 1):
                bend = Sbend(**params, direction=direction, center_postion=False)
                occupied = bend.permittivity[:,0] > 1
                np.testing.assert_array_equal(occupied.sum(0), np.full(20, width))
                self.assertEqual(bend.z, 30)
                self.assertEqual(np.flatnonzero(occupied[:,0])[0]+bend.x, 30-width//2)

    def test_splitter_reverses_geometry(self):
        from photfdtd import Ysplitter
        def parts(direction):
            sample = Ysplitter(grid=grid(), x=30, y=30, z=30, xlength=40, ylength=1,
                               zlength=40, width=4, width_sbend=3, xlength_taper=8,
                               zlength_taper=9, zlength_waveguide=6, direction=direction)
            return sample._internal_objects
        forward = parts(1)
        reverse = parts(-1)
        for one, other in zip(forward, reverse):
            self.assertEqual(one.z+other.z+one.zlength, 61)
            np.testing.assert_array_equal(one.permittivity, other.permittivity[...,::-1])

    def test_integer_period(self):
        for period in (10, 400e-9):
            grating = Grating(period=period, duty_cyle=.3, n_periods=4, grid=grid(40e-9),
                              refractive_index=2., axis='z')
            self.assertEqual([part.zlength for part in grating._internal_objects], [3,7]*4)

