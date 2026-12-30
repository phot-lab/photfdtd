"""Reproduce small guarded volume S-matrix experiments through the local HTTP API."""
import argparse
import json
from copy import deepcopy
from http.client import HTTPConnection
from pathlib import Path
import sys
import threading
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from photfdtd.gui import project, server


def fixture(name):
    # Integral 80/60 nm cells for the 480 x 240 nm core and 960 nm border.
    dx = {"fine":60,"finer":40}.get(name,80)
    cells = lambda nm: round(nm/dx)
    length,width,height = [cells(nm) for nm in (4800,2880,2400)]
    w,h = cells(480),cells(240)
    c = deepcopy(project.DEFAULT)
    c.update(name=name,spacing_nm=dx,shape=[length,width,height],pml=cells(480),
             steps=round((1750 if name=="long" else 1150)*80/dx),backend="numpy",
             background_n=1.444,detectors=[])
    def core(start,end,width_cells):
        return dict(type="waveguide",name="Core",n=3.4757,start=[start,(width-width_cells)//2,(height-h)//2],
                    size=[end-start,width_cells,h])
    c["objects"]=[core(0,length,w)]
    if name.startswith("step"):
        c["objects"]=[core(0,length//2,w),core(length//2,length,2*w)]
    c["sources"]=[dict(type="point",name="Pulse",position=[length//4,width//2,height//2],
                       amplitude=1.,wavelength_nm=1550.,polarization="y",waveform="gaussian")]
    if name=="planar":
        c["shape"][2]=1
        c["objects"][0]["start"][2]=0
        c["objects"][0]["size"][2]=1
        c["sources"][0]["position"][2]=0
    if name=="cw":
        c["sources"][0]["waveform"]="continuous"
        c["steps"]=1850
    return c


def request(app,route,payload=None):
    conn = HTTPConnection(*app.server_address,timeout=300)
    try:
        conn.request("GET" if payload is None else "POST","/api/"+route,
                     body=None if payload is None else json.dumps(payload),
                     headers={"Content-Type":"application/json"})
        resp=conn.getresponse()
        data=resp.read()
        if resp.status not in (200,202):
            raise RuntimeError(f"{route} HTTP {resp.status}: {data.decode()}")
        return json.loads(data) if resp.getheader("Content-Type","").startswith("application/json") else data
    finally:
        conn.close()


def run(folder,names):
    folder.mkdir(parents=True,exist_ok=True)
    with server.create_server(folder/"jobs",0) as app:
        t=threading.Thread(target=app.serve_forever,daemon=True)
        t.start()
        try:
            for name in names:
                c=fixture(name)
                spec=request(app,"smatrix/suggest",c)
                if name!="cw":
                    spec.update(samples=5,min_nm=1530,max_nm=1570)
                # Physical reference planes at x=960 and 3840 nm on both meshes.
                for port,x in zip(spec["ports"],(960,3840)):
                    port["x"]=round(x/c["spacing_nm"])
                if name in ("shift","step_shift"):
                    spec["ports"][0]["x"]+=2
                payload=dict(config=c,spec=spec)
                request(app,"smatrix/validate",payload)
                job=request(app,"smatrix/run",payload)
                prefix="jobs/"+job["id"]
                while job["status"] in ("running","paused","queued"):
                    time.sleep(.5)
                    job=request(app,prefix)
                print(name,job["status"],job["min_available_mib"],job["elapsed_s"],job["error"],flush=True)
                if job["status"]!="completed":
                    raise RuntimeError(job["error"])
                r=request(app,prefix+"/result")
                project.save(folder/(name+".json"),r)
                for ext in ("csv","dat"):
                    (folder/(name+"."+ext)).write_bytes(request(app,prefix+"/export?format="+ext))
                s=np.array(r["real"])+1j*np.array(r["imag"])
                print("S center",s[len(s)//2],"max window",max(r["window_error"]),
                      "max reciprocity",max(r["reciprocity_error"]),flush=True)
        finally:
            app.shutdown()
            t.join()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("names",nargs="+",choices=("straight","shift","step","long","fine","finer","cw","planar","step_shift"))
    args=parser.parse_args()
    run(args.folder,args.names)
