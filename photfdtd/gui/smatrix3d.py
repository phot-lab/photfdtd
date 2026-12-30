"""Single guided channel per X-normal port of a lossless uniform Yee grid."""
import math

import numpy as np

from photfdtd import fdtd
from ._vector_port import vector_mode
from .worker import _setup, host


def port_mode(epsilon, dx, dt, wavelength, polarization="y"):
    """Return peak-normalized E,H in (y,z,x) order and the phase per X cell.

    The real transverse fields share a phase gauge on both ends. Longitudinal
    components carry their Yee quadrature. epsilon uses the same (y,z,x) order.
    """
    if polarization not in ("y", "z"):
        raise ValueError("Select a tangential Y or Z port polarization")
    eps = np.asarray(epsilon)
    if eps.ndim == 2:
        eps = np.repeat(eps[:, :, None], 3, axis=2)
    e, h, b = vector_mode(eps, dx, dt, wavelength, int(polarization == "z"))
    return e, h, 2*math.asin(.5*b)


def _aperture(port):
    return (slice(port["y0"], port["y1"]), slice(port["z0"], port["z1"]))


def _medium(grid, port):
    aperture = _aperture(port)
    x = port["x"]
    def plane(i):
        inverse = host(grid.inverse_permittivity_region((i, *aperture)))
        return np.asarray(inverse[..., [1, 2, 0]], dtype=float)

    reference = plane(x)
    lead = range(x+2) if port["side"] == "left" else range(x-1, grid.shape[0])
    for i in lead:
        if not np.allclose(reference, plane(i), rtol=1e-10, atol=0):
            raise ValueError(f"{port['name']}: Port lead must be uniform to the outer boundary")
    return 1./reference


def _backend_array(grid, array):
    if isinstance(grid.E, np.ndarray):
        return array.astype(grid.E.dtype, copy=False)
    return grid.E.new_tensor(array)


class _Launch:
    """Equivalent electric/magnetic currents across one Yee total-field face."""

    def __init__(self, grid, port, source, epsilon, steps):
        self.grid = grid
        dx, dt = grid.grid_spacing, grid.time_step
        wavelength = source["wavelength_nm"]*1e-9
        e, h, beta = port_mode(epsilon, dx, dt, wavelength, port.get("polarization", "y"))
        self.omega = 2*math.pi*fdtd.c/wavelength
        self.shift = .5*(beta/self.omega - dt)
        self.gaussian = source["waveform"] == "gaussian"
        self.width = min(2*wavelength/fdtd.c, steps*dt/5)
        direction = 1 if port["side"] == "left" else -1
        x = port["x"] - 2*direction
        self.e_index = (x, *_aperture(port), slice(1, 3))
        self.h_index = (x-int(direction > 0), *_aperture(port), slice(1, 3))
        courant = fdtd.c*dt/dx
        # For -X, the incident H and the interface normal both reverse.
        self.e_drive = _backend_array(grid, courant*np.stack(
            (h[..., 1].real/epsilon[..., 0], -h[..., 0].real/epsilon[..., 1]), -1))
        self.h_drive = _backend_array(grid, direction*courant*np.stack(
            (-e[..., 1].real, e[..., 0].real), -1))

    def _wave(self, offset):
        t = self.grid.time_steps_passed*self.grid.time_step + offset
        if self.gaussian:
            t -= 2*self.width
            return math.sin(self.omega*t)*math.exp(-4*math.log(2)*(t/self.width)**2)
        return math.sin(self.omega*t)

    def update_E(self):
        self.grid.E[self.e_index] += self.e_drive*self._wave(self.shift)

    def update_H(self):
        self.grid.H[self.h_index] += self.h_drive*self._wave(0.)


def _bank(epsilon, dx, dt, wavelengths, pol):
    """Build two reciprocity overlap weights per frequency, in sqrt(power)."""
    shape = (len(wavelengths), *epsilon.shape[:2], 2)
    e_weights = np.empty(shape)
    h_weights = np.empty(shape)
    previous = None
    for f, wavelength in enumerate(wavelengths):
        e, h, beta = port_mode(epsilon, dx, dt, wavelength, pol)
        et, ht = e[..., :2].real, h[..., :2].real
        if previous is not None:
            overlap = np.vdot(previous, et)/(np.linalg.norm(previous)*np.linalg.norm(et))
            if abs(overlap) < .9:
                raise ValueError("Mode changed across the band. Narrow the band or select another polarization")
            if overlap < 0:
                et, ht = -et, -ht
        previous = et
        centered = math.cos(.5*beta)
        flux = np.sum(et[..., 0]*ht[..., 1] - et[..., 1]*ht[..., 0])
        if not np.isfinite(flux) or flux <= 0:
            raise ValueError("Port mode must carry positive finite forward power")
        # The grid stores sqrt(eps0)*E_SI and sqrt(mu0)*H_SI. Average power
        # is c dx² cos(βdx/2) Σ(Ey Hz - Ez Hy)/2 for peak phasors.
        # Each of the E/H overlaps contributes half of the forward amplitude.
        gain = dx*math.sqrt(fdtd.c*centered/(8*flux))
        e_weights[f, ..., 0] = gain*ht[..., 1]
        e_weights[f, ..., 1] = -gain*ht[..., 0]
        h_weights[f, ..., 0] = -gain*et[..., 1]/centered
        h_weights[f, ..., 1] = gain*et[..., 0]/centered
    return e_weights, h_weights


class _Tap:
    def __init__(self, grid, port, weights):
        self.sign = 1 if port["side"] == "left" else -1
        x = port["x"]
        y, z = _aperture(port)
        self.e = grid.E[x, y, z, 1:3]
        self.h0 = grid.H[x-1, y, z, 1:3]
        self.h1 = grid.H[x, y, z, 1:3]
        # Keep the projections in float64 even for float32 grid fields.
        self.ew, self.hw = weights

    def sample(self):
        e = np.einsum("fijk,ijk->f", self.ew, host(self.e))
        h = np.einsum("fijk,ijk->f", self.hw, .5*(host(self.h0)+host(self.h1)))
        return e, self.sign*h


def column(c, spec, column, progress=None, *, mode_cache=None):
    """Measure an incident/outgoing power-wave column at two time windows."""
    from .ring import _phase
    from .smatrix import _frequencies, _history

    config = {k: v for k, v in c.items() if k not in ("analysis", "optical", "capture")}
    grid = _setup(config, install_sources=False)
    dt, dx = grid.time_step, grid.grid_spacing
    source, ports = c["sources"][0], spec["ports"]
    frequency = _frequencies(spec)
    wavelengths = fdtd.c/frequency
    omega = 2*np.pi*frequency*dt
    cache = {} if mode_cache is None else mode_cache
    taps = []
    for i, port in enumerate(ports):
        eps = _medium(grid, port)
        pol = port.get("polarization", "y")
        key = (eps.shape, eps.tobytes(), pol, dx, dt, wavelengths.tobytes())
        if key not in cache:
            cache[key] = _bank(eps, dx, dt, wavelengths, pol)
        taps.append(_Tap(grid, port, cache[key]))
        if i == column:
            grid.sources.append(_Launch(grid, port, source, eps, c["steps"]))

    count = _history(c)
    cw = source["waveform"] == "continuous"
    mid = count//2 if cw else round(.8*count)
    # The fits share a common origin within each window for all ports.
    fits = [_phase(n, omega, True) for n in (mid, count-mid)] if cw else None
    spectrum = np.zeros((2, 2, len(frequency), len(taps)), complex)
    start = c["steps"]-count
    for q in range(c["steps"]):
        grid.step()
        t = q-start
        if t >= 0:
            w = int(t >= mid)
            phase = (fits[w][t-w*mid] if cw else np.exp(-1j*t*omega))
            for j, tap in enumerate(taps):
                e, h = tap.sample()
                spectrum[w, 0, :, j] += phase*e
                spectrum[w, 1, :, j] += phase*h
        if progress and ((q+1)%32 == 0 or q+1 == c["steps"]):
            progress(column*c["steps"]+q+1)
    if not cw:
        spectrum[1] += spectrum[0]
    # E and the centered H were sampled after the same grid.step(). H is
    # ahead by dt/2. The public phasor convention is exp(-iωt).
    e = spectrum[:, 0]
    h = spectrum[:, 1]*np.exp(-.5j*omega)[None, :, None]
    return np.stack((e+h, e-h), axis=1).conj()
