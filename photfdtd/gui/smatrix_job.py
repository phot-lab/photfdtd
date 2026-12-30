"""One guarded workbench job for all independently excited matrix columns."""
from pathlib import Path
import csv
import io
import math
import sys

from .project import dumps, load, save


def prepare(request):
    from . import smatrix
    if (not isinstance(request, dict) or set(request) != {"config","spec"}
            or not all(isinstance(v, dict) for v in request.values())):
        raise ValueError("请提交工程与端口设置 / Supply config and spec")
    info = smatrix.validate(request["config"],request["spec"])
    # The bounded result contains at most 401 samples of an 8 by 8 matrix.
    # No intermediate FDTD grid snapshot is retained between excitations.
    info["output_mib"] = max(info.get("output_mib",0),8)
    return info


def solve(folder):
    import numpy as np
    from . import smatrix
    c = load(folder/"config.json")
    spec = load(folder/"ports.json")
    last = 0
    cadence = max(1,c["steps"]//100)
    def progress(step):
        nonlocal last
        if step-last>=cadence or step%c["steps"]==0:
            last = int(step)
            save(folder/"progress.json",last)
    data = smatrix.run(c,spec,progress)
    s = np.asarray(data["real"],float)+1j*np.asarray(data["imag"],float)
    n = len(spec["ports"])
    if s.shape!=(spec["samples"],n,n) or not np.all(np.isfinite(s)):
        raise ValueError("散射矩阵无效 / Invalid scattering matrix")
    data.update(kind="smatrix",spec=spec,config=c,shape=c["shape"],spacing_nm=c["spacing_nm"])
    diagnostics = ("group_delay_s","sigma_max","reciprocity_error","window_error",
                   "incident_leakage","condition_number")
    np.savez(folder/"result.npz",S=s,frequency_hz=data["frequency_hz"],
             wavelength_nm=data["wavelength_nm"],config=dumps(c),spec=dumps(spec),
             axes="frequency,output,input",phasor="exp(-i omega t)",
             **{k:np.asarray(data[k],float) for k in diagnostics if k in data})
    save(folder/"result.json",data)


def table(result):
    """One row for each ordered output/input pair at each frequency."""
    out = io.StringIO(newline="")
    csvout = csv.writer(out)
    metrics = ("sigma_max","reciprocity_error","window_error","incident_leakage","condition_number")
    csvout.writerow(["frequency_hz","wavelength_nm","output","input","real","imag",
                     "power_ratio","phase_rad","group_delay_s",*metrics])
    ports = result["spec"]["ports"]
    for k,hz in enumerate(result["frequency_hz"]):
        diagnostics = [result[m][k] if m in result else "" for m in metrics]
        for i,_ in enumerate(ports):
            for j,_ in enumerate(ports):
                a,b = result["real"][k][i][j],result["imag"][k][i][j]
                delay = result["group_delay_s"][k][i][j] if "group_delay_s" in result else None
                csvout.writerow([hz,result["wavelength_nm"][k],i+1,j+1,a,b,a*a+b*b,
                                 math.atan2(b,a) if a or b else "",delay,*diagnostics])
    return out.getvalue()


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    try:
        solve(destination)
    except Exception as exc:
        save(destination/"error.json",f"{type(exc).__name__}: {exc}"[:500])
        raise
