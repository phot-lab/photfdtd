"""Loopback admission and worker lifecycle with synthetic RAM, no solver."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import Mock, patch

from photfdtd.gui import jobs, project
from photfdtd.gui.server import create_server


class WorkerConfirmationTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = stack.enter_context(TemporaryDirectory())
        self.server = stack.enter_context(create_server(root, 0))
        self.free = jobs.RESUME_MIB + 10
        stack.enter_context(patch.object(jobs, "available_mib", lambda: self.free))
        # Exercise the normal run loop. Only the OS process and its exit
        # code are simulated. Never suspend a real process in this suite.
        self.exitcode = None
        self.child, self.process = Mock(), Mock()
        self.child.poll.side_effect = lambda: self.exitcode
        self.child.wait.side_effect = lambda: self.exitcode
        self.spawn = stack.enter_context(patch.object(
            jobs.subprocess, "Popen", return_value=self.child))
        stack.enter_context(patch("psutil.Process", return_value=self.process))
        stack.enter_context(patch.object(jobs, "trim"))
        stack.callback(self.server.jobs.close)
        th = threading.Thread(target=self.server.serve_forever, args=(.01,))
        th.start()
        stack.callback(th.join)
        stack.callback(self.server.shutdown)
        self.model = deepcopy(project.DEFAULT)
        self.model["shape"] = [256, 120, 70]

    def request(self, path, data=None):
        conn = HTTPConnection(*self.server.server_address, timeout=8)
        try:
            body = None if data is None else json.dumps(data).encode()
            conn.request("GET" if body is None else "POST", "/api/" + path,
                         body, {"Content-Type": "application/json"})
            reply = conn.getresponse()
            return reply.status, json.loads(reply.read())
        finally:
            conn.close()

    def challenge(self):
        code, data = self.request("run", self.model)
        self.assertEqual(code, 409, data)
        self.assertEqual(data["code"], "memory_confirmation")
        self.spawn.assert_not_called()
        self.assertFalse(self.server.jobs.list())
        return {"config":self.model, "memory_confirmation":data["confirmation"]["token"]}

    def wait_for(self, key, status):
        deadline = time.monotonic()+5
        while time.monotonic() < deadline:
            record = self.server.jobs.status(key)
            if record["status"] == status:
                return record
            time.sleep(.01)
        self.fail((status, record))

    def test_concurrent_confirmation_and_cancel_while_paused(self):
        body = self.challenge()
        ready = threading.Barrier(2)
        def submit(_):
            ready.wait(timeout=5)
            return self.request("run", body)
        with ThreadPoolExecutor(2) as pool:
            responses = sorted(pool.map(submit, range(2)), key=lambda v:v[0])
        self.assertEqual([code for code,_ in responses], [202,409])
        key = responses[0][1]["id"]
        self.wait_for(key, "running")
        self.assertEqual(len(self.server.jobs.list()), 1)
        self.spawn.assert_called_once()
        self.free = jobs.PAUSE_MIB - 1
        paused = self.wait_for(key, "paused")
        self.assertEqual(paused["pause_count"], 1)
        self.process.suspend.assert_called_once()
        self.assertEqual(self.request("jobs/"+key+"/cancel", {})[0], 202)
        self.wait_for(key, "cancelled")
        self.child.kill.assert_called_once()
        self.assertIsNone(self.server.jobs.current)
        self.assertEqual(self.request("run",body)[0],409)
        self.spawn.assert_called_once()

    def test_resume_threshold_and_failed_worker(self):
        body = self.challenge()
        code, job = self.request("run", body)
        self.assertEqual(code, 202)
        key = job["id"]
        self.wait_for(key,"running")
        self.free = jobs.PAUSE_MIB - 1
        self.wait_for(key, "paused")
        self.free = jobs.RESUME_MIB - 1
        time.sleep(.15)
        self.process.resume.assert_not_called()
        self.free = jobs.RESUME_MIB
        self.wait_for(key, "running")
        self.process.resume.assert_called_once()
        folder = self.server.jobs.folder(key)
        project.save(folder / "error.json", "controlled failure")
        (folder / "result.npz").write_bytes(b"partial")
        self.exitcode = 9
        result = self.wait_for(key, "failed")
        self.assertEqual(result["error"], "controlled failure")
        self.assertEqual(result["pause_count"], 1)
        self.assertEqual(result["min_available_mib"], jobs.PAUSE_MIB-1)
        self.assertFalse((folder / "result.npz").exists())
        self.assertIsNone(self.server.jobs.current)
        self.assertEqual(self.request("run",body)[0],409)
        self.spawn.assert_called_once()

    def test_free_memory_can_fall_before_the_worker_starts(self):
        body = self.challenge()
        manager = self.server.jobs
        def free():
            if threading.current_thread() is manager.thread:
                return jobs.PAUSE_MIB - 1
            return self.free
        with patch.object(jobs, "available_mib", free):
            code, job = self.request("run", body)
            self.assertEqual(code, 202)
            key = job["id"]
            self.wait_for(key, "paused")
            self.spawn.assert_not_called()
            self.assertEqual(self.request("jobs/"+key+"/cancel", {})[0], 202)
            self.wait_for(key, "cancelled")
            self.spawn.assert_not_called()
        self.assertIsNone(manager.current)

    def test_launch_failure_releases_worker_slot(self):
        body = self.challenge()
        self.spawn.side_effect = OSError("synthetic launch failure")
        code, job = self.request("run",body)
        self.assertEqual(code,202)
        result = self.wait_for(job["id"],"failed")
        self.assertIn("synthetic launch failure",result["error"])
        self.assertIsNone(self.server.jobs.current)
        self.assertEqual(self.request("run",body)[0],409)
        self.spawn.assert_called_once()

    def test_confirmed_completion_is_recoverable(self):
        body = self.challenge()
        code, job = self.request("run", body)
        self.assertEqual(code, 202)
        key = job["id"]
        self.wait_for(key, "running")
        folder = self.server.jobs.folder(key)
        project.save(folder / "result.json", {"done":True})
        (folder / "result.npz").write_bytes(b"stand-in")
        self.exitcode = 0
        self.wait_for(key, "completed")
        restored = jobs.Jobs(Path(folder).parent)
        self.assertEqual(restored.status(key)["step"], self.model["steps"])
        for file in ("config.json","job.json"):
            self.assertNotIn(body["memory_confirmation"],
                             (folder/file).read_text(encoding="utf8"))
