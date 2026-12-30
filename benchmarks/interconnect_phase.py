"""Read straight-guide S result JSONs and compare to the discrete dispersion law.

No FDTD rerun or photfdtd solver import. The independent reference uses
a dense generalized eigenproblem for Hz on the user-specified aperture.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh


def check(filename):
    result = json.loads(filename.read_text(encoding="utf-8"))
    c = result["config"]
    left, right = result["spec"]["ports"]
    guide, = c["objects"]
    assert guide["type"] == "waveguide" and guide["size"][0] == c["shape"][0]
    assert left["side"] == "left" and right["side"] == "right"
    assert all(left[key] == right[key] for key in ("y0", "y1"))
    size = left["y1"] - left["y0"]
    start = guide["start"][1] - left["y0"]
    assert 0 < start < start+guide["size"][1] < size <= 256
    eps = np.full(size, c["background_n"]**2, dtype=float)
    eps[start:start+guide["size"][1]] = guide["n"]**2
    # Each row of d is one Hz jump across an Ex edge. Both outside
    # values of Hz vanish, and each Ex has its own inverse permittivity.
    d = np.diff(np.pad(np.eye(size), ((1,1),(0,0))), axis=0)
    edge = np.r_[eps, eps[-1]]
    if c.get("yee_average"):
        edge[1:-1] = (eps[:-1]+eps[1:])/2
    stiffness = d.T @ np.diag(1/edge) @ d
    mass = np.diag(1/eps)
    courant = .99/np.sqrt(2.)
    dt = c["spacing_nm"]*1e-9*courant/299792458.
    length = right["x"]-left["x"]

    def reference(f):
        k = 2*np.sin(np.pi*f*dt)/courant
        b2 = eigvalsh(k*k*np.eye(size)-stiffness, mass, subset_by_index=[size-1,size-1])[0]
        phase = length*2*np.arcsin(np.sqrt(b2)/2)
        return phase

    f = np.array(result["frequency_hz"])
    s = np.array(result["real"])+1j*np.array(result["imag"])
    predicted = np.array([reference(x) for x in f])
    through = s[:,[1,0],[0,1]]
    phase_error = abs(np.angle(through*np.exp(-1j*predicted[:,None]))).max()
    power_error = abs(abs(through)**2-1).max()
    print(filename.name, "samples",len(f),"distance_nm",length*c["spacing_nm"],
          "max_phase_error_rad",phase_error,"max_power_error",power_error)
    assert phase_error < 1e-3 and power_error < 1e-3
    if len(f) > 1:
        # Differentiate the analytic phase with respect to angular
        # frequency, independently of the exporter's finite differences.
        h = 1.e8
        exact = np.array([(reference(x+h)-reference(x-h))/(4*np.pi*h) for x in f])
        measured = np.asarray(result["group_delay_s"],float)[:,[1,0],[0,1]]
        center = np.argmin(abs(299792458e9/f - 1550))
        error = abs(exact[:,None]-measured)
        print("delay_fs",measured[center,0]*1e15,"reference_fs",exact[center]*1e15,
              "max_error_fs",error.max()*1e15,"max_interior_error_fs",error[1:-1].max()*1e15)
        assert np.all(error < .2e-15)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("json_results", nargs="+", type=Path)
    for path in cli.parse_args().json_results:
        check(path)
