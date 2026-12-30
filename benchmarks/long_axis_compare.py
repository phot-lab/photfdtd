"""Check CPU/CUDA complex fields and strip phase against a continuous TM slab."""
import cmath
import json
import math
from pathlib import Path
import sys

def check(folder):
    a,b=[json.loads((folder/f).read_text()) for f in ("cpu.json","cuda.json")]
    k=2*math.pi/1550.
    core,clad=2.35,1.444
    v=k*200*math.sqrt(core**2-clad**2)
    lo,hi=0.,min(v,math.pi/2)
    for _ in range(60):
        u=(lo+hi)/2
        if u*math.tan(u)>(core/clad)**2*math.sqrt(v*v-u*u):
            hi=u
        else:
            lo=u
    ref=math.sqrt(core**2-(u/(200*k))**2)
    result={}
    for name in a:
        def waves(d):
            return list(map(complex,d["transmission_real"],d["transmission_imag"]))
        x,y=waves(a[name]),waves(b[name])
        err=max(abs(i-j) for i,j in zip(x,y))
        dz=a[name]["plane_nm"][2]-a[name]["plane_nm"][1]
        ratio=x[1]/x[0]
        angle=cmath.phase(ratio)
        turns=math.ceil((k*clad*dz-angle)/(2*math.pi))
        neff=(angle+turns*2*math.pi)/(k*dz)
        assert clad<neff<core and abs(neff-ref)<.025 and err<1e-10
        result[name]=dict(max_cpu_gpu_complex_difference=err,
                          far_plane_field_ratio_squared=abs(ratio)**2,measured_neff=neff,
                          continuous_tm0_neff=ref,neff_absolute_error=abs(neff-ref))
    return result

if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1])),indent=2))
