"""Exercise persisted analysis actions on an old, single-channel worker file."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd.gui import project
from photfdtd.gui.server import create_server


class AnalysisHistory(unittest.TestCase):
    job_id = "1"*32

    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.folder = self.root / self.job_id
        self.folder.mkdir()
        project.save(self.folder/"job.json",dict(id=self.job_id,name="legacy",
                                                status="completed",created=1.))
        cfg = dict(name="legacy",shape=[9,8,1],spacing_nm=30.,steps=64,
                   detectors=[dict(name="D",position=[4,4,0],component="Ez")])
        project.save(self.folder/"config.json",cfg)
        project.save(self.folder/"result.json",dict(config=cfg,steps=64))
        fields = np.zeros((9,8,1,3))
        fields[:,4,0,2] = np.arange(9)
        np.savez(self.folder/"result.npz",config=project.dumps(cfg),dt_s=1e-15,
                 traces=np.sin(np.arange(64)*2*np.pi/16)[None,:],E=fields,H=-fields)
        self.spec = dict(kind="trace",detector=0,component="Ez")

    @contextmanager
    def running(self):
        with create_server(self.root,0) as srv:
            self.address = srv.server_address
            thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval":.05})
            thread.start()
            try:
                with patch.object(srv.jobs,"start",side_effect=AssertionError("unexpected FDTD")):
                    yield srv
            finally:
                srv.shutdown()
                thread.join()

    def request(self,path,payload=None):
        conn = HTTPConnection(*self.address,timeout=10)
        try:
            conn.request("GET" if payload is None else "POST",
                         "/api/jobs/"+self.job_id+"/"+path,
                         body=None if payload is None else json.dumps(payload),
                         headers={"Content-Type":"application/json"})
            res = conn.getresponse()
            body = res.read()
            return res.status,json.loads(body) if "json" in res.getheader("Content-Type","") else body
        finally:
            conn.close()

    def ok(self,path,payload=None):
        status, reply=self.request(path,payload)
        self.assertEqual(status,200,repr(reply)[:256])
        return reply

    def raw_hashes(self):
        return {f:sha256((self.folder/f).read_bytes()).hexdigest()
                for f in ("config.json","result.json","result.npz","job.json")}

    def test_persistence_export_and_missing_data(self):
        before=self.raw_hashes()
        with self.running():
            first=self.ok("analyses")
            self.assertEqual(first["analyses"],[])
            saved=self.ok("analyses",dict(action="create",revision=first["revision"],
                                           name="My trace",analysis=self.spec))
            key=saved["selected"]
            self.assertTrue(key)
            calculated=self.ok("analyze",{"id":key})["optics"]
            self.assertEqual(calculated["y"],self.ok("analyze",{"analysis":self.spec})["optics"]["y"])
            self.assertEqual(len(calculated["y"]),64)
            code,bad=self.request("analyze",{"analysis":dict(self.spec,component="Hx")})
            self.assertEqual(code,422,bad)
            self.assertTrue(bad["missing"])
            self.assertIn("error_en",bad)
            self.assertEqual(self.request("analyze",{"analysis":dict(self.spec,detector=True)})[0],400)
            duplicate=self.ok("analyses",dict(action="duplicate",id=key,revision=saved["revision"]))
            second=duplicate["selected"]
            self.assertNotEqual(key,second)
            changed=self.ok("analyses",dict(action="update",id=second,name="Final profile",
                                            analysis=dict(kind="profile",axis="x",position=[0,4,0],
                                                          component="Ez"),revision=duplicate["revision"]))
            self.assertEqual(self.ok("analyze",{"id":second})["optics"]["y"],list(range(9)))
            conflict=dict(action="delete",id=key,revision=saved["revision"])
            self.assertEqual(self.request("analyses",conflict)[0],409)
            self.assertEqual(self.ok("analyses")["revision"],changed["revision"])
        with self.running():
            self.assertEqual(self.ok("analyses")["analyses"],changed["analyses"])
            query="?kind=optics&analysis="+second+"&format="
            self.assertEqual(len(self.ok("export"+query+"csv").splitlines()),10)
            self.assertIn(b"<svg",self.ok("plot"+query+"svg"))
            deleted=self.ok("analyses",dict(action="delete",id=key,revision=changed["revision"]))
            self.assertEqual([a["id"] for a in deleted["analyses"]],[second])
        self.assertEqual(before,self.raw_hashes())

    def test_stale_revision_and_resource_guard(self):
        with self.running() as server:
            initial=self.ok("analyses")
            request=dict(action="create",revision=initial["revision"],name="Trace",analysis=self.spec)
            with ThreadPoolExecutor(max_workers=2) as pool:
                status=list(pool.map(lambda _: self.request("analyses",request)[0],range(2)))
            self.assertEqual(sorted(status),[200,409])
            saved=self.ok("analyses")
            self.assertEqual(len(saved["analyses"]),1)
            key=saved["analyses"][0]["id"]
            with patch("photfdtd.gui.server.available_mib",return_value=510):
                self.assertEqual(self.request("analyze",{"id":key})[0],409)
                self.assertEqual(self.request("plot?kind=optics&analysis="+key+"&format=png")[0],409)
            self.assertEqual(self.ok("analyses")["analyses"],saved["analyses"])
            self.assertIsNone(server.jobs.current)
            self.assertEqual(len(server.jobs.list()),1)


if __name__=="__main__":
    unittest.main()
