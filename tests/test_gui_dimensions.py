"""All spatial variants go through the production HTTP and voxel paths."""
import json
from http.client import HTTPConnection
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd.gui import devices
from photfdtd.gui.server import create_server


class DimensionalCatalog(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.server = create_server(scratch.name, 0)
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .03})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def api(self, route, payload=None, status=200):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        try:
            body = json.dumps(payload).encode() if payload is not None else None
            conn.request("POST" if body else "GET", "/api/"+route, body,
                         {"Content-Type":"application/json"})
            response = conn.getresponse()
            content = response.read()
            self.assertEqual(response.status, status, f"{route} {content[:300]}")
            return json.loads(content)
        finally:
            conn.close()

    def check_mesh(self, obj):
        if obj["type"] in ("waveguide", "box"):
            # These exact rectangular solids are drawn directly from start and size.
            return
        result = self.api("preview", obj)
        self.assertEqual(result["shape"], obj["size"])
        expected = devices.mask_for(obj)
        rebuilt = np.zeros_like(expected)
        for x, y, z, count, material in result["runs"]:
            rebuilt[x, y, z:z+count] = material
        np.testing.assert_array_equal(rebuilt, expected)

    def test_every_dimension_and_original_default(self):
        api = self.api("config")
        catalog = api["dimensions"]
        self.assertEqual(set(catalog), set(api["examples"]+api["controls"]+api["soi"]))
        for kind, dims in catalog.items():
            route = ("controls/" if kind in api["controls"] else "examples/")+kind
            expected = [3] if kind in ("fiber", "circle", "ellipsoid", "cone", *api["soi"]) else [2, 3]
            self.assertEqual(dims, expected)
            original = self.api(route)
            for dim in dims:
                with self.subTest(kind=kind, dimension=dim):
                    c = self.api(f"{route}?dimension={dim}")
                    if dim == dims[0]:
                        self.assertEqual(c, original)
                    self.assertEqual(sum(n>1 for n in c["shape"]), dim)
                    self.assertEqual(self.api("validate", c)["config"], c)
                    if dim != 3:
                        continue
                    src, = c["sources"]
                    self.assertEqual(src["type"], "plane")
                    self.assertEqual(src["polarization"], "y")
                    self.assertGreater(len(c["detectors"]), 0)
                    periodic = kind in ("grating", "tff")
                    if periodic:
                        self.assertEqual(src["position"][1:], [0,0])
                        self.assertEqual(src["size"][1:], c["shape"][1:])
                        self.assertEqual(c["optical"], kind)
                    else:
                        for key in ("optical", "analysis", "capture"):
                            self.assertNotIn(key, c)
                    for item in c["sources"]+c["detectors"]:
                        for axis, n in enumerate(c["shape"]):
                            pad = 0 if periodic and axis else c["pml"]
                            start = item["position"][axis]
                            self.assertGreaterEqual(start, pad)
                            self.assertLessEqual(start+item.get("size",[1,1,1])[axis], n-pad)
                    for obj in c["objects"]:
                        self.check_mesh(obj)
        self.assertFalse(self.server.jobs.list())

    def test_invalid_dimension_never_falls_back(self):
        for kind in ("soi_strip", "soi_rib"):
            self.api("examples/"+kind+"?dimension=2", status=400)
            self.api("examples/"+kind+"?spacing_nm=15", status=400)
            fine = self.api("examples/"+kind+"?dimension=3&spacing_nm=10")
            self.assertEqual(fine["spacing_nm"], 10)
            self.assertEqual(self.api("validate", fine)["config"], fine)
        self.api("examples/waveguide?spacing_nm=20", status=400)
        for value in ("0", "", "1", "4", "3.0", "2&dimension=3", "xyz"):
            self.api("examples/sbend?dimension="+value, status=400)
        self.api("examples/fiber?dimension=2", status=400)
        self.api("controls/phc_w1?dimension=9", status=400)
        self.api("examples/phc_w1?dimension=3", status=404)


if __name__ == "__main__":
    unittest.main()
