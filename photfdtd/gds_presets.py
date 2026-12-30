"""Explicit, editable positive-mask examples for photonic GDS files.

Names and layer/datatype numbers are process-specific. Heights are nominal,
in nm above the oxide interface. Refractive indices are illustrative constants
near 1550 nm. Infer neither a process nor mask polarity from layer numbers.
"""


def _solid(layer, name, thickness, n=3.476):
    return dict(layer=layer, datatype=0, name=name, n=n, z_nm=0,
                thickness_nm=thickness, polarity="positive")


def _markers():
    # Virtual drawing and recognition geometry in SiEPIC EBeam.
    return [dict(layer=layer, datatype=datatype, name=name, skip=True)
            for layer, datatype, name in ((1, 99, "Waveguide"), (1, 10, "PinRec"),
                                          (1, 11, "PinRecM"), (68, 0, "DevRec"),
                                          (10, 0, "Text"), (99, 0, "FloorPlan"),
                                          (81, 0, "FbrTgt"))]


PRESETS = {
    "ebeam": dict(
        name="SiEPIC EBeam · SOI 220 / 90 nm",
        source="https://github.com/SiEPIC/SiEPIC_EBeam_PDK/blob/master/klayout/EBeam/EBeam.lyp",
        layers=[_solid(1, "Si", 220), _solid(2, "Si - 90 nm rib", 90), *_markers()]),
    "ebeam_sin": dict(
        name="SiEPIC openEBL · SiN 400 nm",
        source="https://github.com/SiEPIC/openEBL-2024-10-SiN",
        layers=[_solid(4, "SiN", 400, 2.0), *_markers()]),
    "gdsfactory": dict(
        name="gdsfactory gpdk · SOI 220 / 150 / 90 nm",
        source="https://github.com/gdsfactory/gdsfactory/blob/main/gdsfactory/gpdk/layer_map.py",
        # These are positive slab polygons. SHALLOW_ETCH (2/6) and
        # DEEP_ETCH (3/6) require a process-specific boolean operation.
        layers=[_solid(1, "WG", 220), _solid(2, "SLAB150", 150),
                _solid(3, "SLAB90", 90)]),
}
