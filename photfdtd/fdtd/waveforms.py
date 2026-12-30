# reverse literate programming?

from math import sin, cos, sqrt, log, exp

from numpy import pi

# For Hanning window pulses
def hanning(f, t, n, phase_shift=0.0):
    """n-cycle Hann-windowed sine, with f in Hz, t in s and phase in rad."""
    if n <= 0 or f <= 0:
        raise ValueError("Hann pulse cycles and frequency must be positive")
    if t < 0 or t >= n / f:
        return 0.0
    omega_t = 2 * pi * f * t
    return 0.5 * (1 - cos(omega_t / n)) * sin(omega_t + phase_shift)

# 添加于 2023.5.14
def pulse_oscillation(frequency, t, pulselength, offset, phase_shift=0.0):
    """
    标准高斯脉冲
    https://optics.ansys.com/hc/en-us/articles/360034382854-Plane-wave-and-beam-source-Simulation-object
    https://www.rp-photonics.com/gaussian_pulses.html
    :param frequency:中心频率
    :param t
    :param pulselength: The full-width at half-maximum (FWHM) power temporal duration of the pulse. 脉宽（半高全宽）
    :param offset: 脉冲中心
    :return:
    """
    w_center = frequency * 2 * pi # 中心波长
    if pulselength <= 0:
        raise ValueError("Gaussian power FWHM must be positive")
    return sin(-w_center * (t - offset) + phase_shift) * exp(
        -2 * log(2) * ((t - offset) / pulselength) ** 2)

"""

Recipes for Z measurements usually specify gaussian or gaussian derivative input pulses.

Presumably because unlike a unit step or simply gated sine,
they're smooth, introducing minimal numerical noise, while retaining broadband frequency components.

I don't know what advantages the gaussian derivative provides over the gaussian.

These gaussian pulses are normalized to have a peak value of 1.0.

For derivation, see
https://github.com/0xDBFB7/fdtd_PCB_extensions/blob/master/normalizedgaussian.nb.pdf

http://www.cse.yorku.ca/~kosta/CompVis_Notes/fourier_transform_Gaussian.pdf
http://www.sci.utah.edu/~gerig/CS7960-S2010/handouts/04%20Gaussian%20derivatives.pdf

"""

fwhm_constant = 2.0 * sqrt(2.0 * log(2))


def normalized_gaussian_pulse(x, fwhm, center=0.0):
    # '''
    # x - input value, usually time
    # fwhm - waveform Full Width Half Maximum
    # Center - just for convenience, used to move waveform time around
    # '''
    # apparently FWHM of t is properly called "full duration half maximum",
    # but I've never heard that used

    # TODO: flag on input type and use backend?

    sigma = fwhm / fwhm_constant
    return exp(-(((x - center) ** 2.0) / (2.0 * (sigma ** 2.0))))


def normalized_gaussian_derivative_pulse(x, fwhm, center=0.0):
    sigma = fwhm / fwhm_constant
    return (
        exp((1.0 / 2.0) - ((x - center) ** 2.0) / (2.0 * sigma ** 2.0)) * (x - center)
    ) / sigma
