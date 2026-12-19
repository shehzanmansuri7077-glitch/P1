"""Offline tests with synthetic pixels, weights, positions, and a mocked release feed."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


studio = load("studio", "app/studio.py")
launcher = load("launcher", "launcher-v1.py")
np = studio.np


class Positions:
    def detectMultiScale(self, image, **kwargs):
        return [(32, 60, 96, 96), (34, 62, 96, 96), (252, 76, 96, 96)]


class Checks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name)
        app = self.project / "P1_App"
        app.mkdir()
        for mod, attr, val in [(studio, "PROJECT", self.project), (launcher, "PROJECT", self.project),
                               (launcher, "APP", app)]:
            p = patch.object(mod, attr, val)
            p.start()
            self.addCleanup(p.stop)

    def test_frame_and_worker(self):
        weights = np.zeros(studio.COUNT, dtype="<f4")
        weights[-1] = 24
        blob = np.full((240, 400, 4), 255, np.uint8).tobytes()
        model = studio.CPUModel(weights.tobytes())
        result = studio.visit_frame(blob, "400x240", model, Positions())
        self.assertEqual([(a["age"], a["label"]) for a in result["people"]], [(24, 1), (24, 1)])
        engine = studio.Engine()
        engine.autoframe = False
        engine.payload = weights.tobytes()
        engine.backend = "cpu"
        try:
            engine.start()
            job = lambda frame: studio.Job(frame, "0.1,0.2,0.4", "400x240")
            self.assertEqual(engine.run(job(blob[:10]))['state'], 'error')
            self.assertEqual(engine.run(job(blob[:3]+bytes([0])+blob[4:]))['state'], 'error')
            valid = engine.run(job(blob))
            self.assertEqual((valid["state"], valid["age"], valid["label"]), ("ok", 24, 1))
        finally:
            engine.close()
        self.assertIsNone(engine.proc)

    def test_csv(self):
        data = dict(source="sample", start=None, zone=330,
                    rows=[[1, 250, 24, 1], [2, 250, 68.5, 1], [3, 500, 60, 0], [4, 501, 60.01, 0]])
        result = studio.save_visits(data)
        folder = self.project / "P1_private_visits"
        with (folder / result["name"]).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["senior_over_60"] for r in rows], ["No", "Yes", "No", "Yes"])
        self.assertEqual(rows[0]["gender_model_label"], "Female")
        self.assertEqual(rows[0]["visit_time"], "00:00:00.250")
        self.assertEqual(rows[0]["source"], "sample")
        for invalid in ([[1, 1, 24, 1], [1, 2, 24, 1]], [[1, 2, "=3", 1]], [[1, 3, float('nan'), 0]]):
            with self.assertRaises(ValueError):
                studio.save_visits(dict(data, rows=invalid))
        self.assertEqual(len(list(folder.glob("*"))), 1)

    def test_shared_viewers(self):
        markup = (ROOT / "app/portrait.html").read_text(encoding="utf-8")
        with studio.LocalServer(None, markup) as server:
            for payload in (server.page, server.visits):
                self.assertNotIn(b"__P1_TRACKING__", payload)
                self.assertNotIn(b"__P1_SESSION__", payload)
                self.assertIn(server.key.encode(), payload)
                self.assertIn(studio.VERSION.encode(), payload)
                self.assertEqual(payload.count(b"function inspectHair("), 1)
                self.assertEqual(payload.count(b"function route("), 1)
                self.assertEqual(payload.count(b"class VisitBook"), 1)

    def test_visit_times(self):
        for source,start,expected in [
                ("video", None, "00:00:00.250"),
                ("video", 0, "1970-01-01T05:30:00.250+05:30"),
                ("camera", 0, "1970-01-01T05:30:00.250+05:30")]:
            data = dict(source=source, start=start, zone=330, rows=[[1,250,60,0],[3,500,60.01,1]])
            result = studio.save_visits(data)
            path = self.project / "P1_private_visits" / result["name"]
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["visit_id"] for r in rows], ["V001", "V003"])
            self.assertEqual([r["senior_over_60"] for r in rows], ["No", "Yes"])
            self.assertEqual(rows[0]["visit_time"], expected)
            self.assertEqual(rows[0]["source"], source)

    def test_setup_and_update(self):
        package = {path: (ROOT / path).read_bytes() for path in
                   ["release.json"] + ["app/" + name for name in launcher.FILES]}
        def mock(url, *args):
            return package[url.split("/" + "a"*40 + "/")[1]]
        with patch.object(launcher, "download", mock):
            old = launcher.install("a"*40, None, lambda _: "y")
            self.assertEqual(launcher.current(), old)
            launcher.shortcuts()
            launcher.shortcuts()
            start = self.project / "Start P1 Studio.cmd"
            self.assertIn(b"--start", start.read_bytes())
            self.assertIn(b"--update", (self.project / "Update P1 Studio.cmd").read_bytes())
            self.assertEqual(launcher.install("a"*40, old), old)
            test = dict(old, version="6.3.0")
            package["release.json"] = json.dumps(test).encode()
            package["app/studio.py"] += b"# corrupted"
            with self.assertRaises(ValueError):
                launcher.install("a"*40, old, lambda _: "y")
            self.assertEqual(launcher.current(), old)
            self.assertFalse((launcher.APP / "6.3.0").exists())
            package["app/studio.py"] = (ROOT / "app/studio.py").read_bytes()
            self.assertEqual(launcher.install("a"*40, old, lambda _: "n"), old)
            self.assertEqual(launcher.install("a"*40, old, lambda _: "y"), test)
            self.assertEqual(launcher.current(), test)
            self.assertTrue((launcher.APP / old["version"] / "studio.py").exists())

    def test_manual_mode_when_detector_is_missing(self):
        engine = studio.Engine()
        engine.autoframe = False
        engine.detector_reason = "missing"
        app = studio.Studio(engine)
        app.status = {"state": "ready"}
        status = app.snapshot()
        self.assertEqual(status["state"], "ready")
        self.assertFalse(status["auto"])
        self.assertEqual(status["detector"], "missing")
        blob = bytes([128, 128, 128, 255]) * (128 * 128)
        with self.assertRaises(studio.StudioError):
            studio.visit_frame(blob, "128x128", None, None)
        with patch.object(studio, "probe_locator", return_value="ok"):
            with patch.object(studio, "CHECKPOINT", Path(__file__)):
                with patch.object(studio, "install_detector") as installer:
                    self.assertEqual(studio.prepare_detector(), "ok")
                    installer.assert_not_called()

    def test_detector_install_is_scoped(self):
        from types import SimpleNamespace
        target = self.project / "opencv"
        def fake_install(args, **kwargs):
            self.assertIn("--no-deps", args)
            self.assertIn("--require-hashes", args)
            self.assertIn("--only-binary=:all:", args)
            req = Path(args[args.index("-r")+1]).read_text()
            self.assertIn(studio.detector_package()[1], req)
            folder = Path(args[args.index("--target")+1]) / "cv2"
            folder.mkdir(parents=True)
            (folder / "__init__.py").touch()
            return SimpleNamespace(returncode=0)
        with patch.object(studio, "detector_folder", return_value=target), patch.object(
                studio, "ROOT", self.project/"version"), patch.object(
                    studio.subprocess, "run", side_effect=fake_install):
            with patch.object(studio, "probe_locator", return_value="runtime"):
                self.assertEqual(studio.install_detector(), "runtime")
                self.assertFalse(target.exists())
            with patch.object(studio, "probe_locator", return_value="ok"):
                self.assertEqual(studio.install_detector(), "ok")
                self.assertTrue((target/"cv2/__init__.py").is_file())

    def test_repository_guard(self):
        meta = dict(id=launcher.REPO_ID, full_name=launcher.REPO, owner={"login":launcher.REPO.split("/")[0]},
                    default_branch="main", private=False)
        head = {"ref":"refs/heads/main","object":{"type":"commit","sha":"a"*40}}
        with patch.object(launcher, "download", side_effect=[json.dumps(meta),json.dumps(head)]):
            self.assertEqual(launcher.latest(), "a"*40)
        for change in [{"id":1},{"owner":{"login":"other"}},{"full_name":"other/P1"},{"private":True}]:
            with patch.object(launcher,"download",return_value=json.dumps(dict(meta,**change))):
                with self.assertRaises(ValueError):
                    launcher.latest()


if __name__ == "__main__":
    unittest.main()
