"""Local API and admission-control regression tests, without real RAM pressure."""
from copy import deepcopy
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd.gui.jobs import Busy, Jobs
from photfdtd.gui.project import DEFAULT, validate
from photfdtd.gui.server import create_server


class WorkbenchTests(unittest.TestCase):
    def test_served_project_previews(self):
        """Every served object must serialize, and the mesh fallback must agree."""
        with TemporaryDirectory() as root, create_server(root, 0) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                def request(path, obj=None):
                    conn = HTTPConnection(*server.server_address, timeout=30)
                    try:
                        body = json.dumps(obj) if obj is not None else None
                        conn.request("POST" if body else "GET", "/api/" + path,
                                     body=body, headers={"Content-Type": "application/json"})
                        response = conn.getresponse()
                        raw = response.read()
                        self.assertEqual(response.status, 200, raw[:256])
                        result = json.loads(raw)
                        # Python's default decoder would silently accept NaN or Infinity.
                        json.dumps(result, allow_nan=False)
                        return result
                    finally:
                        conn.close()

                initial = request("config")
                projects = {"default": initial["config"]}
                for group in ("examples", "controls"):
                    for kind in initial[group]:
                        projects[kind] = request(group + "/" + kind)
                self.assertIn("ring", projects)
                body = json.dumps(projects["ring"]["objects"][0])
                conn = HTTPConnection(*server.server_address, timeout=10)
                try:
                    conn.request("POST", "/api/preview?mesh=invalid", body=body,
                                 headers={"Content-Type": "application/json"})
                    self.assertEqual(conn.getresponse().status, 400)
                finally:
                    conn.close()
                with patch("photfdtd.gui.server.available_mib", return_value=2048):
                    for name, project in projects.items():
                        for i, obj in enumerate(project["objects"]):
                            with self.subTest(project=name, index=i):
                                preview = request("preview", obj)
                                fallback = request("preview?mesh=1", obj)
                                self.assertNotIn("outlines", fallback)
                                self.assertEqual(fallback["shape"], preview["shape"])
                                self.assertTrue(preview["runs"])
                                self.assertEqual(fallback["runs"], preview["runs"])
                                if name == "ring" and i == 0:
                                    self.assertTrue(preview.get("outlines"))
                self.assertEqual(server.jobs.list(), [])
            finally:
                server.shutdown()
                thread.join()

    def test_validation(self):
        model = deepcopy(DEFAULT)
        self.assertGreater(validate(model)["output_mib"], 0)
        for field, bad in (
            ("steps", True), ("shape", [512] * 3), ("shape", [0, 64, 1]),
            ("backend", "eval"), ("pml", 20), ("background_n", float("nan")),
            ("spacing_nm", float("inf")), ("sources", []),
            ("sources", DEFAULT["sources"] * 2),
        ):
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                validate(dict(DEFAULT, **{field: bad}))
        model["detectors"][0]["position"][0] = 2
        with self.assertRaises(ValueError):
            validate(model)
        model = deepcopy(DEFAULT)
        model["objects"][0]["size"][2] = 30
        with self.assertRaises(ValueError):
            validate(model)

    def test_api_boundaries(self):
        with TemporaryDirectory() as root, create_server(root, 0) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                def call(path, headers=None, body=None):
                    conn = HTTPConnection(*server.server_address, timeout=5)
                    try:
                        conn.request("POST" if body else "GET", path, body=body, headers=headers or {})
                        res = conn.getresponse()
                        return res.status, res.read()
                    finally:
                        conn.close()

                self.assertEqual(call("/")[0], 200)
                self.assertEqual(call("/app.js")[0], 200)
                self.assertEqual(call("/modes.js")[0], 200)
                self.assertEqual(call("/pcf.js")[0], 404)
                self.assertEqual(call("/../server.py")[0], 404)
                self.assertEqual(call("/api/jobs/..")[0], 404)
                self.assertEqual(call("/api/config", {"Origin": "https://example.org"})[0], 403)
                self.assertEqual(call("/api/config", {"Host": "example.org"})[0], 403)
                headers = {"Content-Type": "application/json"}
                self.assertEqual(call("/api/run", body="{}")[0], 400)
                self.assertEqual(call("/api/run", headers, "{")[0], 400)
                self.assertEqual(call("/api/validate", headers, json.dumps(DEFAULT))[0], 200)
                self.assertEqual(json.loads(call("/api/config")[1])["config"], DEFAULT)
                self.assertEqual(call("/api/examples/__unknown__")[0], 404)
                initial = json.loads(call("/api/config")[1])
                from photfdtd.gui.examples import CONTROLS, QUALIFIED
                self.assertEqual(initial["examples"], sorted(QUALIFIED))
                self.assertEqual(initial["controls"], sorted(CONTROLS))
                for kind in {obj["type"] for obj in initial["devices"]} - QUALIFIED:
                    self.assertEqual(call("/api/examples/" + kind)[0], 404)
                with patch("photfdtd.gui.server.available_mib", return_value=2048):
                    status, body = call("/api/validate", headers, json.dumps(DEFAULT))
                    old = json.loads(body)
                    self.assertEqual(status, 200)
                    self.assertNotIn("_physical", old["config"])
                    self.assertEqual(old["report"]["actual_pml_nm"], DEFAULT["pml"]*DEFAULT["spacing_nm"])
                    def remesh(model, size, **changes):
                        request = dict(config=model, spacing_nm=size, **changes)
                        code, response = call("/api/remesh", headers, json.dumps(request))
                        self.assertEqual(code, 200, response[:256])
                        return json.loads(response)

                    finer = remesh(DEFAULT, 30)
                    self.assertEqual(finer["report"]["duration_fs"], old["report"]["duration_fs"])
                    self.assertNotEqual(finer["config"]["shape"], DEFAULT["shape"])
                    back = remesh(finer["config"], DEFAULT["spacing_nm"])
                    self.assertEqual(back["config"]["shape"], DEFAULT["shape"])
                    self.assertEqual(back["config"]["steps"], DEFAULT["steps"])
                    self.assertIn("_physical", back["config"])
                    self.assertEqual(call("/api/remesh", headers, "{}")[0], 400)
                    def analysis(config, kind):
                        code, response = call("/api/analysis", headers,
                                              json.dumps(dict(config=config, kind=kind)))
                        self.assertEqual(code, 200, response[:256])
                        return json.loads(response)

                    for invalid in ({}, {"kind":"bad", "config":DEFAULT},
                                    {"kind":"rt", "config":[]}, {"kind":"focus","config":{},"a":3}):
                        self.assertEqual(call("/api/analysis", headers, json.dumps(invalid))[0], 400)
                    self.assertEqual(call("/api/analysis/input", headers, "[]")[0], 400)
                    self.assertIsNone(json.loads(call("/api/analysis/input", headers,
                                                      json.dumps(DEFAULT))[1])["detector"])
                    for device, kind in (("tff","rt"), ("fwg","focus"),("ysplitter","ports")):
                        c = json.loads(call("/api/examples/"+device)[1])
                        c.pop("optical",None)
                        c.pop("capture",None)
                        c["name"] = "Imported project"
                        if kind == "ports":
                            code, payload = call("/api/analysis/input",headers,json.dumps(c))
                            self.assertEqual(code,200)
                            probe = json.loads(payload)["detector"]
                            self.assertGreater(probe["position"][0],c["sources"][0]["position"][0])
                            c["detectors"].insert(0,probe)
                        c["analysis"] = analysis(c,kind)
                        self.assertEqual(c["analysis"]["kind"],kind)
                        code, payload = call("/api/validate",headers,json.dumps(c))
                        self.assertEqual(code,200,payload[:256])
                        restored = json.loads(payload)["config"]
                        self.assertEqual(restored["analysis"],c["analysis"])
                        restored["optical"] = device
                        self.assertEqual(call("/api/validate",headers,json.dumps(restored))[0],400)
                        c["detectors"].clear()
                        self.assertEqual(call("/api/validate",headers,json.dumps(c))[0],400)
                    invalid = dict(config=DEFAULT, spacing_nm=40, pml_nm=50000)
                    self.assertEqual(call("/api/remesh", headers, json.dumps(invalid))[0], 400)
                    _, payload = call("/api/examples/ysplitter")
                    branch = json.loads(payload)
                    half = remesh(branch, 15)
                    self.assertEqual(half["config"]["shape"][2], 1)
                    self.assertEqual(half["report"]["actual_shape_nm"][2], 0)
                    original = remesh(half["config"], branch["spacing_nm"])
                    for key in ("objects", "sources", "detectors", "shape", "steps"):
                        self.assertEqual(original["config"][key], branch[key])
                    for kind in CONTROLS:
                        self.assertEqual(call("/api/examples/" + kind)[0], 404)
                        status, body = call("/api/controls/" + kind)
                        self.assertEqual(status, 200)
                        self.assertEqual(json.loads(body)["objects"][0]["type"], "phc_waveguide")
                    self.assertEqual(call("/api/controls/sbend")[0], 404)
                    # Each launchable guided template should permit its entire
                    # output bank to be selected after the run.
                    from photfdtd.gui import recordings
                    for device in ("waveguide","sbend","taper","ysplitter","mmi",
                                   "directional_coupler","mzi","phc_w0","phc_w1"):
                        route = "controls" if device in CONTROLS else "examples"
                        model = json.loads(call(f"/api/{route}/{device}")[1])
                        self.assertEqual(model["capture"]["kind"], "ports")
                        n = len(model["detectors"])
                        spec = dict(kind="ports",input=-1,outputs=list(range(n)),directions=[1]*n)
                        meta = recordings.describe(model)
                        self.assertTrue(meta["input_probe"])
                        self.assertEqual(len(meta["windows"]), n+1)
                        recordings._request(deepcopy(model),meta,spec)
                        model["analysis"] = spec
                        self.assertEqual(call("/api/validate",headers,json.dumps(model))[0],400)
                    status, body = call("/api/pcf/preview", headers, json.dumps(initial["pcf"]))
                    self.assertEqual(status, 200)
                    self.assertEqual(json.loads(body)["config"], initial["pcf"])
                    self.assertNotIn("neff", json.loads(body))
                    self.assertEqual(call("/api/pcf", headers, json.dumps(DEFAULT))[0], 400)
                    self.assertEqual(call("/api/validate", headers, json.dumps(initial["pcf"]))[0], 400)
                    self.assertEqual(call("/api/pcf/cancel", headers, "{}")[0], 200)
                    for kind in ("sbend", "taper", "ysplitter", "mmi"):
                        with self.subTest(example=kind):
                            status, body = call("/api/examples/" + kind)
                            self.assertEqual(status, 200)
                            project = json.loads(body)
                            main, *leads = project["objects"]
                            self.assertEqual(main["type"], kind)
                            self.assertEqual(project["shape"][2], 1)
                            self.assertEqual(project["sources"][0]["profile"], "mode")
                            self.assertEqual(len(leads), 1 + len(project["detectors"]))
                            for lead in leads:
                                # No starter strip may run through the device.
                                x = lead["start"][0]
                                self.assertTrue(x + lead["size"][0] == main["start"][0]
                                                or x == main["start"][0] + main["size"][0])
                self.assertEqual(json.loads(call("/api/config")[1])["config"], DEFAULT)
                self.assertEqual(server.jobs.list(), [])
            finally:
                server.shutdown()
                thread.join()

    def test_low_memory_rejects_without_allocating(self):
        with TemporaryDirectory() as root, patch("photfdtd.gui.jobs.available_mib", return_value=600):
            jobs = Jobs(root)
            with self.assertRaises(Busy):
                jobs.start(DEFAULT)
            self.assertEqual(jobs.list(), [])

    def test_worker_pause_resume(self):
        with TemporaryDirectory() as root:
            jobs = Jobs(root)
            child, process = Mock(), Mock()
            child.poll.side_effect = [None, None, 1, 1]
            child.wait.return_value = 1
            record = dict(step=0, min_available_mib=1500, pause_count=0)
            with patch("photfdtd.gui.jobs.subprocess.Popen", return_value=child), \
                    patch("psutil.Process", return_value=process), \
                    patch("photfdtd.gui.jobs.trim"), \
                    patch("photfdtd.gui.jobs.available_mib", side_effect=[1500, 740, 940]):
                jobs._run(record, Path(root))
            process.suspend.assert_called_once_with()
            process.resume.assert_called_once_with()
            self.assertEqual(record["pause_count"], 1)
            self.assertEqual(record["min_available_mib"], 740)
            self.assertEqual(record["status"], "failed")


if __name__ == "__main__":
    unittest.main()
