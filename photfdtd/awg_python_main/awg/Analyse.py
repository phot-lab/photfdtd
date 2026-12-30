"""Compatibility import for the legacy single-argument analyser."""
import numpy as np

from .spectral_analysis import Analyse as _Analyse


class Analyse(_Analyse):
    def __init__(self, results, lambda_c=None, channel_spacing=None):
        x = np.asarray(results.wavelength)
        if lambda_c is None:
            lambda_c = (x[0]+x[-1])/2
        if channel_spacing is None:
            peaks = np.sort(x[np.argmax(np.abs(results.transmission), axis=0)])
            channel_spacing = np.median(np.diff(peaks)) if peaks.size > 1 else x[-1]-x[0]
        super().__init__(results, lambda_c, channel_spacing)
