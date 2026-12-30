import numpy as np
from scipy.constants import physical_constants

from .overlap_calculator import _axes, _check_mesh

_Z0 = physical_constants["characteristic impedance of vacuum"][0]
from photfdtd import Grid, Solve

class IntercoreCoupling:
    def __init__(self, grid_spacing, Em_data, En_data, lam, neigs, refractive_index_data_m, background_index, m, n,
                 *, magnetic_units="auto", axis=None, section=0):
        """First-order coupling in m^-1 on co-registered, uniformly sampled planes.

        Wavelength is in metres. Raw fields default to SI. Solve records use
        Z0*H. Override with magnetic_units="si" or "scaled" when importing.
        The reference modes must have positive power and real background n.
        """
        if magnetic_units not in ("auto", "si", "scaled"):
            raise ValueError("magnetic_units must be auto, si or scaled")
        if not np.isfinite(lam) or lam <= 0:
            raise ValueError("Wavelength must be positive")
        self.axes = _axes(Em_data, En_data, axis)
        _check_mesh(Em_data, En_data)
        self.section = section
        self.units = magnetic_units
        self.grid_spacing = grid_spacing
        self.Em_data = Em_data
        self.En_data = En_data
        self.lam = lam
        self.neigs = neigs
        self.refractive_index_data_m = refractive_index_data_m
        self.background_index = background_index
        self.m = m
        self.n = n

    def calculate_intercore_coupling(self, Em_x, Hm_x, Em_y, Hm_y, Em_z, Hm_z, En_x, Hn_x, En_y, Hn_y, En_z, Hn_z):
        u, v, w = self.axes
        e, h = (Em_x, Em_y, Em_z), (Hm_x, Hm_y, Hm_z)
        f, g = (En_x, En_y, En_z), (Hn_x, Hn_y, Hn_z)
        index = np.asarray(self.refractive_index_data_m)
        if index.ndim == 4:
            index = index.take(self.section, axis=w)
        if index.ndim == 2:
            index = index[..., None]
        if index.ndim != 3 or index.shape[-1] not in (1, 3):
            raise ValueError("Expected a transverse refractive-index map or XYZ volume with components")
        shape = index.shape[:2]
        if any(np.shape(a) not in (shape, ()) for a in (*e, *h, *f, *g)):
            raise ValueError("Fields and refractive-index planes must have the same spatial shape")

        def flux(a, b, record):
            scaled = self.units == "scaled" or (self.units == "auto" and
                                                record is not None and "effective_index" in record)
            density = a[u] * np.conj(b[v]) - a[v] * np.conj(b[u])
            power = np.broadcast_to(density.real, shape).sum() * (1 if scaled else _Z0)
            if not np.isfinite(power) or power <= 0:
                raise ValueError("Each input mode must carry positive forward power")
            return power

        # Cell areas cancel between the numerator and the geometric mean
        # of the modal fluxes. The 1/2 converts delta(epsilon) to delta(beta).
        fm, fn = flux(e, h, self.Em_data), flux(f, g, self.En_data)
        overlap = sum(np.sum(np.conj(e[i]) * f[i] *
                             (index[..., i % index.shape[-1]]**2 - self.background_index**2))
                      for i in range(3))
        if not np.isfinite(overlap):
            raise ValueError("Non-finite overlap")
        return (np.pi / self.lam) * overlap / (np.sqrt(fm) * np.sqrt(fn))

    def extract_and_calculate_overlap(self):
        def mode(data, i):
            return [data[k+a][i] for a in "xyz" for k in "EH"]
        result = np.empty((min(self.neigs, len(self.Em_data["Ex"])),
                           min(self.neigs, len(self.En_data["Ex"]))), dtype=complex)
        for i, j in np.ndindex(result.shape):
            result[i, j] = self.calculate_intercore_coupling(*mode(self.Em_data, i), *mode(self.En_data, j))
            print(f"k{self.m}{self.n} [{i+1}, {j+1}] = {result[i, j]} m^-1")
        return result

    @staticmethod
    def calculate_modes(foldername, fiber, background_index, neigs):
        grid = Grid(
            grid_xlength=125e-6, grid_ylength=125e-6, grid_zlength=1, grid_spacing=500e-9,
            permittivity=background_index ** 2, foldername=foldername
        )

        grid.add_object(fiber)

        refractive_index_distribution = grid._grid.inverse_permittivity ** -0.5
        solve = Solve(grid=grid, axis="z", filepath=grid.folder, index=0)
        solve.plot()
        grid.save_fig(axis="z", axis_number=0)

        data = solve.calculate_mode(
            lam=1550e-9, neff=1.4504, neigs=neigs, x_boundary_low="pml", y_boundary_low="pml",
            x_boundary_high="pml", y_boundary_high="pml", background_index=background_index
        )
        Solve.draw_mode(filepath=solve.filepath, data=data, content="real_part",number=neigs)

        return data, refractive_index_distribution

