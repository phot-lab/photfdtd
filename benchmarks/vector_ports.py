"""3D straight-guide check with the same launch plane as the workbench."""
import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd import fdtd
from photfdtd.gui._vector_port import vector_mode
from photfdtd.gui.project import validate
from photfdtd.gui.worker import setup, host


def project(axis, preferred, backend="numpy"):
    """Rotate the same 520 nm × 280 nm strip into the three coordinate frames."""
    u, v = (axis+1) % 3, (axis+2) % 3
    order = np.argsort((u, v, axis))

    def xyz(i, j, k):
        return [int((i, j, k)[a]) for a in order]

    return dict(
        name="3D guided port", backend=backend, shape=xyz(61, 49, 61), spacing_nm=40,
        pml=6, schema_version=2, steps=1200, background_n=1.444,
        objects=[dict(name="Si", type="waveguide", n=3.4757, start=xyz(24, 21, 0),
                      size=xyz(13, 7, 61))],
        sources=[dict(name="Mode", type="plane", polarization="xyz"[(u, v)[preferred]],
                      amplitude=1., waveform="gaussian", wavelength_nm=1550, profile="mode",
                      position=xyz(6, 6, 12), size=xyz(49, 37, 1))],
        detectors=[dict(name="D1", type="block", position=xyz(6, 6, 38), size=xyz(49, 37, 1))])


def run(axis, preferred, backend):
    gc.collect()
    config = validate(project(axis, preferred, backend))["config"]
    g = setup(config)
    u, v = (axis+1) % 3, (axis+2) % 3
    p = config["pml"]
    length = config["steps"]
    dx = config["spacing_nm"] * 1e-9
    wl = config["sources"][0]["wavelength_nm"] * 1e-9

    def index(at):
        rect = [slice(p, -p)]*3
        rect[axis] = slice(at, at+1)
        return tuple(rect)

    def rotate(values):
        return values.transpose(u, v, axis, 3)[:, :, 0, :][..., [u, v, axis]]

    eps = 1/rotate(host(g.inverse_permittivity_region(index(12))))[..., 0]
    e, h, b = vector_mode(eps, dx, g.time_step, wl, preferred)
    centered = np.sqrt(1.-.25*b*b)
    # First two components are transverse. The longitudinal electric
    # component sits half a cell downstream of the reference plane.
    e[..., 2] *= np.exp(-1j*np.arcsin(.5*b))
    sample = g.E[index(20)]
    shape = (2, 2, length, *sample.shape)
    cpu = isinstance(sample, np.ndarray)
    record = np.empty(shape, dtype=sample.dtype) if cpu else sample.new_empty(shape)
    views = [(g.E[index(i)], g.H[index(i-1)], g.H[index(i)]) for i in (20, 38)]
    for q in range(length):
        g.step()  # all materials are lossless
        for i, (electric, left, right) in enumerate(views):
            record[i, 0, q] = electric
            record[i, 1, q] = .5*(left+right)

    def cross(a, b):
        return np.sum(a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0])

    def overlap(a, b):
        return abs(np.vdot(a, b)) / (np.linalg.norm(a)*np.linalg.norm(b))

    omega = 2*np.pi*fdtd.c*g.time_step/wl
    normal = cross(e, h.conj()).real
    if normal <= 0:
        raise ValueError("Expected a forward propagating port")

    def measure(fraction):
        count = round(fraction*length)
        phase = np.exp(-1j*omega*np.arange(count))

        def phasor(values):
            # Split real/imaginary projection to avoid a large complex copy.
            a = host(values[:count]).reshape(count, -1)
            return rotate((phase.real @ a + 1j*(phase.imag @ a)).reshape(sample.shape))

        result = []
        for r in record:
            electric = phasor(r[0])
            magnetic = phasor(r[1]) * np.exp(-.5j*omega)
            ce = cross(electric, h.conj())/normal
            ch = cross(e.conj(), magnetic)/(normal*centered)
            result.append(dict(forward=abs((ce+ch)/2)**2, reverse=abs((ce-ch)/2)**2,
                               net=cross(electric, magnetic.conj()).real,
                               overlap=overlap(electric, e), transverse=overlap(electric[..., :2], e[..., :2])))
        inc, out = result
        return dict(T=out["forward"]/inc["forward"], flux=out["net"]/inc["net"],
                    reverse=out["reverse"]/out["forward"], overlap=out["overlap"],
                    transverse=out["transverse"])

    answer = measure(1.)
    answer["delta90"] = answer["T"]-measure(.9)["T"]
    return dict(axis="xyz"[axis], polarization=config["sources"][0]["polarization"],
                backend=backend, **answer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="numpy")
    args = parser.parse_args()
    for axis in range(3):
        for preferred in (0, 1):
            print(json.dumps(run(axis, preferred, args.backend), allow_nan=False), flush=True)
