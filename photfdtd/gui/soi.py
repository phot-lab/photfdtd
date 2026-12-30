"""Air-clad SOI comparison projects. Dimensions are specified in nanometres."""
import math


SOI = frozenset({"soi_strip", "soi_rib"})
SILICON, OXIDE, AIR = 3.476, 1.444, 1.


def example(kind, spacing_nm=None, *, waveform="continuous"):
    """Generate the nominal geometry anew, including the slab fill fraction.

    The 10 nm reference resolves every silicon boundary. At 20 nm the
    outermost 10 nm of each slab wing is homogenized with 10 nm of air.
    The isotropic volume average of epsilon preserves silicon area and
    tangential displacement for uniform tangential E, not normal response.
    """
    dx = 20 if spacing_nm is None else spacing_nm
    if kind not in SOI or dx not in (10, 20) or waveform not in ("continuous", "gaussian"):
        raise ValueError("Select soi_strip or soi_rib at 20 nm or 10 nm and a supported waveform")
    dx = int(dx)
    nx, ny, nz = 2880//dx, 2000//dx, 3360//dx
    box, core, y0, width = 2000//dx, 220//dx, 760//dx, 500//dx
    slab, remainder = divmod(90 if kind == "soi_rib" else 0, dx)
    objects = []

    def layer(name, n, y, span, z, thickness, obj_type="box"):
        objects.append(dict(name=name, type=obj_type, n=n,
                            start=[0, y, z], size=[nx, span, thickness]))

    layer("SiO2 BOX", OXIDE, 0, ny, 0, box)
    if slab:
        layer("Si slab", SILICON, 0, ny, box, slab)
        if remainder:
            fraction = remainder/dx
            n = math.sqrt(fraction*SILICON**2 + (1-fraction)*AIR**2)
            layer("Si-air 50% left", n, 0, y0, box+slab, 1)
            layer("Si-air 50% right", n, y0+width, ny-y0-width, box+slab, 1)
    layer("Si ridge" if slab else "Si strip", SILICON, y0, width, box+slab, core-slab, "waveguide")
    # Limit the fine-grid aperture to 126² cells for the sparse port solve.
    center_y, center_z = 1010//dx, 2110//dx
    sy, sz = (75, 79) if dx == 20 else (126, 126)
    y, z = center_y-sy//2, center_z-sz//2
    source = dict(name="S1", type="plane", position=[500//dx, y, z], size=[1, sy, sz],
                  polarization="y", profile="mode", wavelength_nm=1550,
                  amplitude=1., waveform=waveform)
    detector = dict(name="D1", type="line", position=[2360//dx, y, center_z],
                    size=[1, sy, 1], component="Ey")
    title = "rib (90 nm slab, 50% fill interface)" if remainder else (
        "rib (90 nm slab)" if slab else "strip")
    return dict(name=f"SOI {title} · 500×220 nm · 3D", backend="numpy", schema_version=2,
                shape=[nx, ny, nz], pml=240//dx, spacing_nm=dx, steps=62000//dx,
                background_n=AIR, yee_average=True, objects=objects, sources=[source],
                detectors=[detector])


def section(config):
    """Centered 1.26 µm square PEC mode window, identical at both resolutions."""
    dx = int(config["spacing_nm"])
    return dict(config=config, params=dict(axis="x", position=config["sources"][0]["position"][0],
                start=[380//dx, 1480//dx], size=[1260//dx]*2, wavelength_nm=1550,
                boundary="pec", polarization="y", count=1))
