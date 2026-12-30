"""Exercise the actual JS geometry paths with Node, without starting a browser."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd.gui import devices
from photfdtd.gui._modes import MODE3D
from photfdtd.gui.examples import CONTROLS, QUALIFIED, SOI, control, dimensions, example
from photfdtd.gui.project import BACKENDS, DEFAULT, validate
from photfdtd.gui.remesh import remesh, report


@unittest.skipUnless(shutil.which("node"), "JavaScript regression needs Node.js 18+")
class ProjectionTests(unittest.TestCase):
    def test_switching_and_projection(self):
        node = shutil.which("node")
        major = int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"]))
        if major < 18:
            self.skipTest("Node.js 18+ required")
        projects = {kind: validate(example(kind, capture=True))["config"] for kind in sorted(QUALIFIED)}
        previews = {kind: devices.preview(projects[kind]["objects"][0])
                    for kind in ("sbend", "taper", "ysplitter", "mmi")}
        ring = projects["ring"]["objects"][0]
        previews["ring"] = devices.preview(ring)
        initial = dict(devices=devices.DEVICES, config=DEFAULT, backends=BACKENDS, mode3d=MODE3D,
                       soi=sorted(SOI), dimensions={kind: dimensions(kind) for kind in QUALIFIED | CONTROLS | SOI},
                       examples=sorted(QUALIFIED), controls=sorted(CONTROLS))
        volumes = {kind: validate((control if kind in CONTROLS else example)(
            kind, dimension=3, capture=True))["config"] for kind in QUALIFIED | CONTROLS}
        original = validate(DEFAULT)
        original["report"] = report(original["config"])
        finer = remesh(DEFAULT, 35)
        thin = remesh(finer["config"], 35, pml_nm=212)
        edited = remesh(thin["config"], 35, duration_fs=40.123)
        restored = remesh(edited["config"], DEFAULT["spacing_nm"])
        local = remesh(DEFAULT, 40, mesh_regions=[
            dict(axis="y", start_nm=1200, end_nm=1680, spacing_nm=20, growth=1.3)])
        uniform = remesh(local["config"], 40, mesh_regions=[])
        fixture = dict(initial=initial, examples=projects, previews=previews, volumes=volumes,
                       soi={kind:{dx:validate(example(kind,dx))["config"] for dx in (10,20)} for kind in SOI},
                       volumeMesh=devices.preview(volumes["ring"]["objects"][0]),
                       mesh=dict(original=original, finer=finer, thinPml=thin,
                                 edited=edited, restored=restored, local=local, uniform=uniform),
                       controls={k: validate(control(k, capture=True))["config"] for k in CONTROLS},
                       ringMesh=devices.preview(ring, outlines=False))
        script = Path(__file__).with_name("gui_projection.cjs")
        subprocess.run([node, "--max-old-space-size=96", str(script)],
                       input=json.dumps(fixture).encode(), check=True, timeout=40)


if __name__ == "__main__":
    unittest.main()
