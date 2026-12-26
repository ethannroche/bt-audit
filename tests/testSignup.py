"""Exercise the loopback companion with reserved addresses and temporary storage."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stderr, redirect_stdout
from http.client import HTTPConnection
import io
import json
import os
from pathlib import Path
import sqlite3
import stat
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab import server
sys.path.pop(0)


def sample_zip():
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as pack:
        pack.writestr("exercise.txt", "Synthetic practice only")
    return buffer.getvalue()


def form(**fields):
    data = dict(email="learner@example.org", practice_updates=False, version="v1")
    return json.dumps(dict(data, **fields)).encode()


@unittest.skipUnless(os.name == "posix", "Private companion needs POSIX file permissions")
class TestSignup(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.db = self.folder / "private" / "signup.sqlite"
        self.index = self.folder / "index.html"
        self.index.write_text("{{SIGNUP_MODE}} {{CSRF_TOKEN}}")
        self.enterContext(patch.object(server, "INDEX", self.index))
        self.bundle = sample_zip()
        self.pack = self.enterContext(patch.object(server, "build_pack", return_value=self.bundle))
        self.http = self.enterContext(server.Server(self.db, port=0))
        worker = Thread(target=self.http.serve_forever, kwargs={"poll_interval": .01})
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(self.http.shutdown)
        self.headers = {"Origin": self.http.origin, "X-CSRF-Token": self.http.token,
                        "Content-Type": "application/json"}

    def request(self, body=None, *, route="/pack", method="POST", headers=None):
        with closing(HTTPConnection(*self.http.server_address, timeout=4)) as client:
            client.request(method, route, body, self.headers if headers is None else headers)
            response = client.getresponse()
            return response.status, response.headers, response.read()

    def rows(self):
        with closing(sqlite3.connect(self.db)) as db:
            return db.execute("SELECT * FROM signups ORDER BY email").fetchall()

    def test_local_index_zip_and_no_logs(self):
        out = io.StringIO()
        with redirect_stderr(out), redirect_stdout(out):
            self.assertEqual(self.http.server_address[0], "127.0.0.1")
            status, headers, data = self.request(route="/", method="GET", headers={})
            self.assertEqual(status, 200)
            self.assertEqual(data.decode(), "demo " + self.http.token)
            self.assertEqual(headers["Cache-Control"], "no-store")
            self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
            status, headers, data = self.request(form(email="  Learner@EXAMPLE.Org "))
            self.assertEqual(status, 200)
            self.assertEqual(headers["Content-Type"], "application/zip")
            self.assertEqual(data, self.bundle)
            self.assertEqual(self.request(route="/?learner@example.org", method="GET")[0], 404)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(self.rows(), [("learner@example.org", 0, "v1")])
        self.assertEqual(stat.S_IMODE(self.db.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.db.parent.stat().st_mode), 0o700)

    def test_duplicate_does_not_change_consent_in_either_direction(self):
        for choice in (False, True):
            self.assertEqual(self.request(form(practice_updates=choice))[0], 200)
            self.assertEqual(self.request(form(email="User@Class.Test", practice_updates=not choice))[0], 200)
        self.assertEqual(self.rows(), [("learner@example.org", 0, "v1"), ("user@class.test", 1, "v1")])
        self.assertEqual(server.stats(self.db), {"unique_emails": 2, "practice_updates": 1})

    def test_atomic_concurrent_duplicate(self):
        emails = ["Learner@example.com", " LEARNER@example.com "] * 3
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda email: self.request(form(email=email))[0], emails))
        self.assertEqual(results, [200] * len(emails))
        self.assertEqual(self.rows(), [("learner@example.com", 0, "v1")])

    def test_origin_host_and_csrf_are_mandatory(self):
        for name in ("X-CSRF-Token", "Origin"):
            incomplete = {k: v for k, v in self.headers.items() if k != name}
            self.assertEqual(self.request(form(), headers=incomplete)[0], 403)
        for name, value in (("Host", "outside.example"), ("Origin", "null"),
                            ("Sec-Fetch-Site", "cross-site"), ("X-CSRF-Token", "incorrect")):
            self.assertEqual(self.request(form(), headers={**self.headers, name: value})[0], 403)
        for path in ("/pack", "/index.html", "/../signup.sqlite", "/stats", "//"):
            self.assertEqual(self.request(method="GET", route=path)[0], 404)
        self.assertEqual(self.request(method="OPTIONS")[0], 405)
        self.assertEqual(self.rows(), [])

    def test_bad_mail_non_demo_and_ambiguous_consent_rejected(self):
        invalid = [form(email="learner@invalid.invalid"), form(email="a@..test"),
                   form(email="a..z@example.org"), form(practice_updates=1), form(version="v2"),
                   form(csv="sample"), b'{"email":"learner@example.org","version":"v1"}',
                   form()[:-1] + b',"practice_updates":true}', b'\xff']
        for body in invalid:
            status, _, data = self.request(body)
            self.assertEqual(status, 400)
            self.assertEqual(set(json.loads(data)), {"error"})
        self.assertFalse(self.pack.called)
        self.assertEqual(self.rows(), [])

    def test_no_uploads_and_rate_limit(self):
        self.assertEqual(self.request(b"x" * (server.BODY_LIMIT + 1))[0], 413)
        self.assertEqual(self.request(form(), headers={**self.headers, "Content-Type": "text/csv"})[0], 415)
        self.assertEqual(self.request(form(), headers={**self.headers, "Transfer-Encoding": "chunked"})[0], 400)
        for _ in range(server.POST_LIMIT - 3):
            self.assertEqual(self.request(form(email="student@example.net"))[0], 200)
        status, headers, _ = self.request(form())
        self.assertEqual(status, 429)
        self.assertEqual(headers["Retry-After"], str(server.WINDOW))
        self.assertEqual(self.rows(), [("student@example.net", 0, "v1")])

    def test_build_error_never_stores_or_echoes_data(self):
        self.pack.side_effect = RuntimeError("learner@example.org")
        status, _, data = self.request(form())
        self.assertEqual(status, 500)
        self.assertNotIn(b"learner", data)
        self.assertEqual(self.rows(), [])

    def test_path_controls_and_symlinks(self):
        link = self.folder / "linked"
        link.symlink_to(self.db.parent, target_is_directory=True)
        public = self.folder / "public"
        public.mkdir(mode=0o755)
        public.chmod(0o755)
        for path in (link / "new.sqlite", server.LAB / "bad.sqlite", Path("relative.db"), public / "new.sqlite"):
            with self.assertRaises(ValueError):
                server.private_path(path, create=True)
        with self.assertRaises(ValueError):
            server.connect(self.db, signup=True).close()
        bad = self.db.parent / "alias"
        bad.symlink_to(self.db)
        with self.assertRaises(ValueError):
            server.private_path(bad)
        with patch.object(server, "INDEX", bad):
            self.assertEqual(self.request(method="GET", route="/")[0], 500)
        Path(str(self.db) + "-journal").symlink_to(self.index)
        self.assertEqual(self.request(form())[0], 500)
        self.assertEqual(self.index.read_text(), "{{SIGNUP_MODE}} {{CSRF_TOKEN}}")
