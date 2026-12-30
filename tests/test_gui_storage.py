"""Local result paths and persistence, entirely isolated from user archives."""
import http.client
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd._paths import results_root
from photfdtd.gui.server import create_server


class TestStorage(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name).resolve()
        self.first, self.next = self.base/"first", self.base/"实验 项目"/"second"
        self.settings = self.base/".photfdtd"/"gui-settings.json"
        for ctx in (patch.object(Path, "home", return_value=self.base),
                    patch("photfdtd.gui.storage.default_root", return_value=self.first),
                    patch.dict(os.environ, PHOTFDTD_DATA_DIR="")):
            ctx.start()
            self.addCleanup(ctx.stop)

    @contextmanager
    def serve(self, root=None):
        with create_server(root, 0) as srv:
            self.server = srv
            running = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": .03})
            running.start()
            try:
                yield
            finally:
                srv.shutdown()
                running.join()

    def request(self, route="/api/storage", body=None, expected=200):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        try:
            if body is None:
                conn.request("GET", route)
            else:
                conn.request("POST", route, json.dumps(body), {"Content-Type":"application/json"})
            response = conn.getresponse()
            data = json.loads(response.read())
            self.assertEqual(response.status, expected, str(data)[:300])
            return data
        finally:
            conn.close()

    def switch(self, path, status=200, previous=None):
        old = previous or self.server.jobs.root
        return self.request(body=dict(path=str(path), previous=str(old)), expected=status)

    def test_roundtrip_across_roots_and_python(self):
        key = "a"*32
        folder = self.first/key
        mode = self.first/"modes"/key
        for child in (folder, mode):
            child.mkdir(parents=True)
            (child/"result.json").write_text('{"keep": 1}', encoding="utf-8")
        (folder/"job.json").write_text(json.dumps(dict(id=key, status="completed", created=21)))
        (mode/"summary.json").write_text(json.dumps(dict(id=key, created=9)))
        with self.serve():
            self.assertEqual(self.request()["path"], str(self.first))
            state = self.switch(self.next)
            self.assertEqual(self.next, results_root())
            self.assertEqual(state["history"], [str(self.first)])
            self.assertFalse((self.next/key).exists())
            self.assertEqual(self.request(f"/api/jobs/{key}/result"), {"keep":1})
            self.switch(self.first, 409, self.first)
        with self.serve():
            self.assertEqual(self.server.jobs.root, self.next)
            self.assertEqual(len(self.request("/api/jobs")["jobs"]), 1)
            self.assertEqual(self.request(f"/api/jobs/{key}/result"), {"keep":1})
            self.assertEqual(self.request("/api/modes")["jobs"][0]["id"], key)
            self.assertEqual(self.request(f"/api/modes/{key}/result"), {"keep":1})
            self.switch(self.first)
            self.assertEqual(results_root(), self.first)
            self.assertEqual((folder/"result.json").read_text(), '{"keep": 1}')

    def test_browse_and_reject_invalid_targets(self):
        (self.base/"note.txt").write_text("not listed")
        with self.serve():
            listing = self.request("/api/storage/browse", dict(path=str(self.base)))
            self.assertIn("first", listing["directories"])
            self.assertNotIn("note.txt", listing["directories"])
            self.assertGreater(listing["free_mib"], 0)
            for path in ["test", "../a", "//remote/share", "\\\\server\\a",
                         self.base.anchor, self.base/"note.txt", self.base/("a"*32),
                         self.base/".."/"other", ""]:
                self.switch(path, 400)
            with patch("photfdtd.gui.storage.shutil.disk_usage") as usage:
                usage.return_value.free = 32*2**20
                self.switch(self.next, 400)
            self.assertFalse(self.next.exists())
            with patch("photfdtd.gui.storage.os.replace", side_effect=PermissionError):
                self.switch(self.next, 400)
            self.assertEqual(self.server.jobs.root, self.first)
            self.assertFalse(self.settings.exists())

    def test_busy_and_process_overrides(self):
        with self.serve():
            jobs = self.server.jobs
            jobs.current = "b"*32
            try:
                self.switch(self.next, 409)
            finally:
                jobs.current = None
            with jobs.render_lock:
                self.switch(self.next, 409)
            self.assertFalse(self.next.exists())
            self.switch(self.next)
        before = self.settings.read_bytes()
        with patch.dict(os.environ, PHOTFDTD_DATA_DIR=str(self.base/"env")):
            with self.serve(self.base/"cli"):
                self.assertEqual(self.request()["override"], "cli")
                self.assertEqual(self.server.jobs.root, self.base/"cli")
                self.switch(self.first, 409)
            with self.serve():
                self.assertEqual(self.request()["override"], "env")
                self.assertEqual(self.server.jobs.root, results_root())
                self.switch(self.first, 409)
        self.assertEqual(before, self.settings.read_bytes())
