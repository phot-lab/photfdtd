"""Spatial quadrature for collocated SI or normalized field samples."""
import numpy as np

from .fdtd.constants import c


class Analyse:
    """Integrate (time,N,3) line or (time,Nx,Ny,Nz,3) planar data.

    Line spacing is the sample length in metres, giving W/m. For a plane use a
    scalar or (dx,dy,dz) in metres, giving W. Set units='si' for detector HDF5
    data. Input fields must be collocated. Complex inputs default to peak
    phasors, real arrays to instantaneous samples. Local signs do not separate
    incident and reflected waves. Only the surface-normal component gives
    through-power for a plane.
    """

    def __init__(self, E, H, grid_spacing, *, units="simulation", phasor=None):
        E, H = np.asarray(E), np.asarray(H)
        if E.shape != H.shape or E.ndim not in (3, 5) or E.shape[-1] != 3:
            raise ValueError("Expected matching line or planar E,H recordings")
        if units not in ("simulation", "si"):
            raise ValueError("units must be 'simulation' or 'si'")
        self.grid_spacing = grid_spacing
        step = np.asarray(grid_spacing, dtype=float)
        if not np.all(np.isfinite(step) & (step > 0)):
            raise ValueError("Invalid integration spacing")
        if E.ndim == 3:
            if step.ndim:
                raise ValueError("Pass one physical line sample length")
            self.measure = float(step)
        else:
            active = np.asarray(E.shape[1:-1]) > 1
            if active.sum() != 2 or step.shape not in ((), (3,)):
                raise ValueError("Select a single plane with scalar or (dx,dy,dz) spacing")
            self.measure = np.prod(np.broadcast_to(step, (3,))[active])
        if phasor is None:
            phasor = np.iscomplexobj(E) or np.iscomplexobj(H)
        if not phasor and (np.iscomplexobj(E) or np.iscomplexobj(H)):
            raise ValueError("Provide real instantaneous samples or use peak phasors")
        scale = (c if units == "simulation" else 1.) * (0.5 if phasor else 1.)
        self.P = scale * np.real(np.cross(E, H.conj()))
        self.P_positive = np.maximum(self.P, 0.)
        self.P_negative = np.minimum(self.P, 0.)
        self.calculate_Power()

    def caculate_P(self):
        return self.P

    def calculate_Power(self):
        self.Power = {}
        for sign, data in (("positive", self.P_positive), ("negative", self.P_negative)):
            total = self.measure * data.sum(axis=tuple(range(1, data.ndim-1)), dtype=np.float64)
            for i, axis in enumerate("xyz"):
                self.Power[f"power_{sign}_{axis}"] = total[:, i]
        return self.Power

    def plot(self):
        from matplotlib import pyplot as plt
        for key, series in self.Power.items():
            plt.plot(np.arange(len(series)), series, label=key)
        plt.xlabel("Sample")
        plt.ylabel("Power (W/m)" if self.P.ndim == 3 else "Power (W)")
        plt.legend()
        plt.show()
