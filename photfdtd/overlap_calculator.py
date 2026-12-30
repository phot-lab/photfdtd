import numpy as np

def _axes(first, second, axis=None):
    names = {str(record["axis"]) for record in (first, second) if record is not None and "axis" in record}
    if axis is not None:
        names.add(str(axis))
    if len(names) > 1 or not names.issubset({"x", "y", "z"}):
        raise ValueError("Modes must use the same propagation axis")
    w = "xyz".index(next(iter(names), "z"))
    return (w+1) % 3, (w+2) % 3, w


def _check_mesh(first, second):
    for key in ("grid_spacing_x", "grid_spacing_y"):
        if first is not None and second is not None and key in first and key in second:
            if not np.isclose(first[key], second[key], atol=0, rtol=1e-10):
                raise ValueError("Interpolate fields onto a common mesh before comparing modes")


class OverlapCalculator:
    def __init__(self, grid_spacing, E1_data, E2_data, neigs):
        self.grid_spacing = grid_spacing
        self.E1_data = E1_data
        self.E2_data = E2_data
        self.neigs = neigs
        _check_mesh(E1_data, E2_data)
        self.overlap = self.extract_and_calculate_overlap()

    def calculate_overlap_integral(self, E1_x, H1_x, E2_x, H2_x, E1_y, H1_y, E2_y, H2_y):
        # 计算点乘
        """Power overlap on a common, uniform plane in a right-handed basis.

        Low-level x and y labels denote transverse coordinates, not global
        XYZ. The two cross terms remove arbitrary modal phase and scaling.
        """
        fields = (E1_x, H1_x, E2_x, H2_x, E1_y, H1_y, E2_y, H2_y)
        shapes = {np.shape(a) for a in fields if np.ndim(a)}
        if len(shapes) > 1:
            raise ValueError("Fields must have matching shapes")
        a, b, c, d, e, f, g, h = np.broadcast_arrays(*fields)
        def power(x, y, hx, hy):
            return (x * np.conj(hy) - y * np.conj(hx)).sum()
        ab, ba = power(a, e, d, h), power(c, g, b, f)
        aa, bb = power(a, e, b, f), power(c, g, d, h)
        if not np.all(np.isfinite([aa, bb, ab, ba])) or aa.real <= 0 or bb.real <= 0:
            raise ValueError("Each mode must carry positive forward power")
        return abs((ab * ba / aa).real / bb.real)

    def extract_and_calculate_overlap(self):
        if self.neigs == 0:
            return np.empty((0, 0))
        u, v, _ = _axes(self.E1_data, self.E2_data)
        x, y = "xyz"[u], "xyz"[v]
        result = np.empty((min(self.neigs, len(self.E1_data["E"+x])),
                           min(self.neigs, len(self.E2_data["E"+x]))))
        for i, j in np.ndindex(result.shape):
            args = [data[k+axis][idx] for axis in (x, y)
                    for data, idx in ((self.E1_data, i), (self.E2_data, j)) for k in "EH"]
            result[i, j] = self.calculate_overlap_integral(*args)
            print(f"Overlap integral between mode {i+1} and mode {j+1}: {result[i,j]}")
        return result
