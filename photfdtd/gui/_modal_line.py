"""Matched equivalent currents for a discrete, uniform 2D port."""
from math import asin, exp, log, pi, sin

import numpy as np

from photfdtd import fdtd
from ._modes import slab_mode


class ModalLine(fdtd.LineSource):
    """A Yee total-field interface. No field values are overwritten."""

    def match(self, src, axis, transverse, epsilon):
        grid = self.grid
        dt, dx = grid.time_step, grid.grid_spacing
        direction = src["direction"]
        electric = "xyz".index(self.polarization)
        magnetic = 3 - axis - electric
        sign = 1 if electric == (axis + 1) % 3 else -1
        # Preserve the requested carrier, including non-integer periods.
        self.period = 1. / (self.frequency * dt)
        self._omega = 2 * pi * self.frequency
        k = 2 * dx / (fdtd.c * dt) * sin(.5 * self._omega * dt)
        in_plane = electric == transverse
        first = src["position"][transverse]
        widths = (grid.cell_widths[transverse][first:first+src["size"][transverse]]/dx
                  if hasattr(grid,"_gui_mesh_config") else None)
        field, _, b = slab_mode(epsilon, dx, dt, src["wavelength_nm"] * 1e-9,
                                in_plane=in_plane, return_b=True, average=grid._gui_average,widths=widths)
        # H is needed on the half-cell immediately upstream and half a
        # time step earlier. Use the uncentered modal admittance here.
        self._advance = asin(.5 * b) / self._omega - .5 * dt
        courant = fdtd.c * dt / dx
        e = list(src["position"])
        e[transverse] = slice(e[transverse], e[transverse] + src["size"][transverse])
        h = list(e)
        h[axis] -= int(direction > 0)
        self._slice_e = tuple(e) + (electric,)
        self._slice_h = tuple(h) + (magnetic,)
        factor = k / b if in_plane else b / (k * epsilon)
        if not isinstance(self.profile, np.ndarray):
            field = self.profile.new_tensor(field)
            if not in_plane:
                factor = self.profile.new_tensor(factor)
        self.profile *= field
        self._e_correction = self.profile * (courant * factor)
        self._h_correction = self.profile * (courant * sign * direction)

    def _wave(self, time):
        if self.pulse_type == "gaussian":
            t = time - self.offset
            return sin(-self._omega * t + self.phase_shift) * exp(-2 * log(2) * (t / self.pulse_length)**2)
        return sin(self._omega * time + self.phase_shift)

    def update_E(self):
        t = self.grid.time_steps_passed * self.grid.time_step
        self.grid.E[self._slice_e] += self._e_correction * self._wave(t + self._advance)

    def update_H(self):
        t = self.grid.time_steps_passed * self.grid.time_step
        self.grid.H[self._slice_h] += self._h_correction * self._wave(t)
