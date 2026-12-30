import numpy as np
from tabulate import tabulate


class Analyse:
    """
    Perform analysis on output spectrum.

    参数:
    - lambda_c: 设计的中心波长
    - channel_spacing: 通道间隔
    """

    def __init__(self, results,lambda_c, channel_spacing):
        x = np.asarray(results.wavelength, float)
        T = np.asarray(results.transmission)
        if (x.ndim != 1 or x.size < 2 or np.any(np.diff(x)<=0) or T.ndim != 2 or
                not T.shape[1] or T.shape[0] != x.size or not np.isfinite(x).all() or
                not np.isfinite(T).all() or np.any(T.imag) or np.any(T.real < 0) or channel_spacing <= 0):
            raise ValueError("Require increasing wavelengths and a real, nonnegative power spectrum")
        # Wavelengths in um. Bandwidths and spacings in nm. Missing
        # crossings, fully dark channels and absent neighbours use NaN.
        with np.errstate(divide="ignore"):
            db = 10*np.log10(T.real)
        channels = db.shape[1]
        self.ILs = list(-np.max(db, axis=0))
        self.IL = max(self.ILs)
        self.NU = self.IL-min(self.ILs) if np.isfinite(self.IL) else np.nan
        self.BW1s, self.BW3s, self.center_wavelengths = [], [], []
        for ch in range(channels):
            trace = db[:,ch]
            peak = int(trace.argmax())
            def crossing(direction, drop):
                if not np.isfinite(trace[peak]):
                    return np.nan
                target = trace[peak]-drop
                for i in range(peak+direction, x.size if direction>0 else -1, direction):
                    if trace[i] <= target:
                        j = i-direction
                        if np.isneginf(trace[i]):
                            # An exact zero cannot be interpolated in dB.
                            fraction = 1-10**((target-trace[j])/10)
                        else:
                            fraction = (target-trace[j])/(trace[i]-trace[j])
                        return x[j]+fraction*(x[i]-x[j])
                return np.nan
            for drop, widths in ((1,self.BW1s),(3,self.BW3s)):
                left, right = crossing(-1,drop), crossing(1,drop)
                widths.append(1000*(right-left))
            self.center_wavelengths.append(.5*(right+left))

        self.BW3, self.BW1 = np.min(self.BW3s), np.min(self.BW1s)
        centers = np.asarray(self.center_wavelengths)
        self.center_wavelength = np.mean(centers[(channels-1)//2:channels//2+1])
        self.CS = 1000*np.mean(np.diff(np.sort(centers))) if channels>1 else np.nan
        self.AXs, self.NXs = [], []
        order = np.sign(centers[-1]-centers[0]) if channels>1 and np.isfinite(centers[[0,-1]]).all() else 1
        for ch in range(channels):
            center = lambda_c + order*(ch-(channels-1)/2)*channel_spacing
            half = channel_spacing/8
            idx = np.abs(x-center) <= half
            distance = abs(np.arange(channels)-ch)
            for neighbors, out in ((distance==1,self.AXs), (distance>1,self.NXs)):
                if (not idx.any() or not neighbors.any() or x[0] > center-half or
                        x[-1] < center+half or not np.isfinite(db[idx,ch]).all()):
                    out.append(np.nan)
                else:
                    leakage = np.max(db[np.ix_(idx,neighbors)], axis=1)
                    out.append(np.min(db[idx,ch]-leakage))
        self.AX = np.min(self.AXs)
        self.NX = np.nan if channels < 3 else np.min([v for i,v in enumerate(self.NXs)
                                                      if max(i,channels-1-i)>1])

        self.Value = [
            self.IL,
            self.NU,
            self.center_wavelength * 1e3,
            self.CS,
            self.BW3,
            self.BW1,
            self.AX,
            self.NX,
        ]

    def __str__(self):
        rows = [
            ['Insertion loss [dB]', self.IL],
            ['Loss non-uniformity [dB]', self.NU],
            ['Center wavelength [nm]', self.center_wavelength * 1e3],
            ['Channel spacing [nm]', self.CS],
            ['3dB bandwidth [nm]', self.BW3],
            ['1dB bandwidth [nm]', self.BW1],
            ['Adjacent isolation [dB]', self.AX],
            ['Non-adjacent isolation [dB]', self.NX],
        ]


        # 各通道的插入损耗、中心波长、3dB带宽、1dB带宽
        for idx in range(len(self.ILs)):
             rows.append([f'Channel {idx} IL [dB]', self.ILs[idx]])
             rows.append([f'Channel {idx} Center λ [nm]', self.center_wavelengths[idx] * 1e3])
             rows.append([f'Channel {idx} 3dB BW [nm]', self.BW3s[idx]])
             rows.append([f'Channel {idx} 1dB BW [nm]', self.BW1s[idx]])


        return tabulate(rows, headers=['Metric', 'Value'])

