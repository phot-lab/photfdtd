"""Positive-frequency DFT of uniformly sampled time records."""
from math import ceil
import numpy as np
from .constants import eps0, mu0
from .detectors import BlockDetector, LineDetector, CurrentDetector
from .sources import SoftArbitraryPointSource


def _host(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if isinstance(x, (list, tuple)):
        return np.asarray([_host(item) for item in x])
    return np.asarray(x)


def _point(data, index):
    if data.ndim <= 1:
        return data
    if index is None:
        index = tuple(n // 2 for n in data.shape[1:])
    elif np.isscalar(index):
        index = (index,)
    if len(index) != data.ndim-1:
        raise ValueError("Specify one sample index per spatial dimension")
    return data[(slice(None), *index)]


class FrequencyRoutines:
    """Unwindowed DFT. Padding refines bin spacing, not the resolution 1/(N dt)."""

    def __init__(self, grid, objs):
        self.grid, self.objs = grid, objs

    @staticmethod
    def _window(dt, pair):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("A positive finite sample interval is required")
        nyquist = .5 / dt
        lo, hi = (0., nyquist) if pair is None else pair
        if not 0 <= lo < hi <= nyquist * (1 + 1e-14):
            raise ValueError("Expected 0 <= lower < upper <= Nyquist")
        return lo, hi

    def compute_padding(self, input_data, dt, freq_window_tuple=None,
                        fft_num_bins_in_window=None, fft_bin_freq_resolution=None):
        """Return padding and physical duration. Bin count is a minimum.

        Off-grid endpoints are excluded. A window spanning M-1 frequency
        intervals can contain only M-1 bins if neither endpoint is a bin.
        """
        lo, hi = self._window(dt, freq_window_tuple)
        self.begin_freq, self.end_freq = lo, hi
        n = len(input_data)
        if not n:
            raise ValueError("No time samples")
        df = fft_bin_freq_resolution
        if fft_num_bins_in_window is not None:
            if df is not None:
                raise ValueError("Request either a bin count or a spacing")
            if int(fft_num_bins_in_window) != fft_num_bins_in_window or fft_num_bins_in_window < 2:
                raise ValueError("At least two frequency bins required")
            df = (hi-lo)/(fft_num_bins_in_window-1)
        if df is not None and (not np.isfinite(df) or df <= 0):
            raise ValueError("Frequency spacing must be finite and positive")
        nfft = n if df is None else max(n, ceil((1/dt)/df))
        if fft_num_bins_in_window is not None:
            first = ceil(np.nextafter(lo, -np.inf)*dt*nfft)
            last = int(np.nextafter(hi, np.inf)*dt*nfft)
            if last-first+1 < fft_num_bins_in_window:
                nfft = max(nfft, ceil(fft_num_bins_in_window/((hi-lo)*dt)))
        if nfft > max(n, 2**23):
            raise ValueError("Requested zero padding exceeds 2^23 samples")
        return nfft-n, n*dt

    def compute_frequencies(self, length_with_padding, dt, freq_window_tuple=None):
        lo, hi = self._window(dt, freq_window_tuple)
        freq = np.fft.rfftfreq(length_with_padding, d=dt)
        first = freq.searchsorted(np.nextafter(lo, -np.inf))
        last = freq.searchsorted(np.nextafter(hi, np.inf), side="right")
        return freq, first, last

    def FFT(self, freq_window_tuple=None, fft_num_bins_in_window=None,
            fft_bin_freq_resolution=None, *, component="Ex", index=None,
            amplitude=False, offset_steps=None):
        """Return Hz and complex DFT coefficients for a real trace.

        Detector samples are in SI, taken at the centre unless index is set.
        H and current coefficients are rephased to the E time origin.
        amplitude=True gives peak phasors (DC and Nyquist are not doubled).
        """
        obj = self.objs
        offset = 0.
        if isinstance(obj, (LineDetector, BlockDetector)):
            if component not in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
                raise ValueError("Choose an E or H component")
            offset = .5 if component[0] == "H" else 0.
            field = obj.real_H() if offset else obj.real_E()
            data = _point(field[..., "xyz".index(component[1])], index)
        elif isinstance(obj, SoftArbitraryPointSource):
            data = _point(_host(obj.source_voltage), index) / np.sqrt(eps0)
        elif isinstance(obj, CurrentDetector):
            data = _point(_host(obj.I), index) / np.sqrt(mu0)
            offset = .5
        else:
            data = _host(obj)
        if data.ndim != 1 or not np.isrealobj(data):
            raise ValueError("Select one real time trace")
        dt = self.grid.time_step
        pad, _ = self.compute_padding(data, dt, freq_window_tuple,
                                      fft_num_bins_in_window, fft_bin_freq_resolution)
        n = len(data)+pad
        freq, a, b = self.compute_frequencies(n, dt, freq_window_tuple)
        values = np.fft.rfft(data, n=n)
        if amplitude:
            values /= len(data)
            values[1:None if n % 2 else -1] *= 2
        if offset_steps is not None:
            offset = float(offset_steps)
        if offset:
            values *= np.exp(-2j*np.pi*freq*dt*offset)
        return freq[a:b], values[a:b]

    def impedance(self, freq_window_tuple=None, fft_num_bins_in_window=None,
                  fft_bin_freq_resolution=None):
        """Return Hz and V/I (ohm) for a z-directed point port."""
        if isinstance(self.objs, SoftArbitraryPointSource):
            source, probe = self.objs, self.objs.current_detector
            factor = 1.
            count = len(source.source_voltage)
        elif (isinstance(self.objs, tuple) and len(self.objs) == 2
              and isinstance(self.objs[0], (LineDetector, BlockDetector))
              and isinstance(self.objs[1], CurrentDetector)):
            source, probe = self.objs
            factor = self.grid.grid_spacing_z
            count = len(source.real_E())
        else:
            raise ValueError("Expected a soft source or (field, current) detector pair")
        if len(probe.I) != count:
            raise ValueError("Mismatched voltage and current recordings")
        args = freq_window_tuple, fft_num_bins_in_window, fft_bin_freq_resolution
        freq, volts = FrequencyRoutines(self.grid, source).FFT(*args, component="Ez")
        _, amps = FrequencyRoutines(self.grid, probe).FFT(*args)
        valid = np.abs(amps) > 1e-12*np.max(np.abs(amps), initial=0.)
        return freq, np.divide(volts*factor, amps, out=np.full_like(volts, np.nan), where=valid)

    def plot_impedance(self, *args, **kwargs):
        from matplotlib import pyplot as plt
        f, z = self.impedance(*args, **kwargs)
        plt.plot(f, abs(z))
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("|Z| (ohm)")
        plt.show()

    def S_parameters(self, *args, **kwargs):
        raise NotImplementedError("Requires calibrated incident and outgoing waves")

    def export_touchstone_s2p(self):
        raise NotImplementedError("Requires calibrated S parameters")
