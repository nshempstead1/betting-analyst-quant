"""Local fixtures only. No reads of server files, network or actual keys."""
import contextlib
import io
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from scripts import odds_research_key as k

DUMMY = "synthetic-fixture-01"
FIVE = dict(http=200, used=100, remaining=4_999_900, last=0)
SMALL = dict(http=200, used=499, remaining=1, last=0)


class KeyTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        for n in ("EXISTING", "RESEARCH"):
            obj = patch.object(k, n, Path(d.name) / n)
            obj.start()
            self.addCleanup(obj.stop)
        block = patch.object(k.http.client, "HTTPSConnection")
        self.conn = block.start()
        self.addCleanup(block.stop)
        self.buffer = io.StringIO()
        self.redirect = contextlib.redirect_stdout(self.buffer)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)

    def seed(self, path):
        path.write_text(k.NAME + "=" + DUMMY + "\n")
        path.chmod(0o600)

    def test_starter_unchanged(self):
        self.seed(k.EXISTING)
        before = k.EXISTING.read_bytes()
        with patch.object(k, "probe", return_value=SMALL):
            self.assertEqual(k.run(), 2)
        self.assertIn("KEY_REQUIRED", self.buffer.getvalue())
        self.assertNotIn(DUMMY, self.buffer.getvalue())
        self.assertEqual(k.EXISTING.read_bytes(), before)
        self.assertFalse(k.RESEARCH.exists())

    def test_paid_existing_skips_prompt(self):
        self.seed(k.EXISTING)
        with patch.object(k, "probe", return_value=FIVE), patch.object(k.getpass, "getpass") as ask:
            self.assertEqual(k.run(True), 0)
            ask.assert_not_called()
        self.assertFalse(k.RESEARCH.exists())

    def test_empty_check(self):
        self.assertEqual(k.run(), 2)
        self.conn.assert_not_called()

    def test_refuse_symlinks_and_public_files(self):
        self.seed(k.EXISTING)
        k.RESEARCH.symlink_to(k.EXISTING)
        with self.assertRaises(OSError):
            k.read_key(k.RESEARCH)
        k.EXISTING.chmod(0o644)
        with self.assertRaises(ValueError):
            k.read_key(k.EXISTING)

    def test_no_overwrite(self):
        self.seed(k.RESEARCH)
        with self.assertRaises(FileExistsError):
            k.new_file(DUMMY + "x")
        self.assertEqual(k.RESEARCH.read_text().strip(), k.NAME + "=" + DUMMY)
        self.assertEqual(len(list(k.RESEARCH.parent.iterdir())), 1)

    def test_no_extra_fields_or_shell(self):
        for x in ("abc", "x" * 40 + ";", DUMMY + "\nINJECT=x", "$()" + DUMMY):
            with self.assertRaises(ValueError):
                k.new_file(x)
        self.assertFalse(k.RESEARCH.exists())

    def test_limits(self):
        self.assertEqual(k.classify(FIVE), "READY_5M")
        self.assertEqual(k.classify(dict(FIVE, used=4_900_000, remaining=100_000)), "QUOTA_REVIEW")
        self.assertEqual(k.classify(dict(FIVE, last=1)), "CHECK_FAILED")
        for code in (301, 429, 503):
            self.assertEqual(k.classify(dict(http=code)), "CHECK_FAILED")

    def test_request_is_quota_only(self):
        conn = self.conn.return_value
        response = conn.getresponse.return_value
        response.status = 200
        response.getheader.side_effect = lambda key, default: str(FIVE[key.split("-")[-1]])
        self.assertEqual(k.probe(DUMMY), FIVE)
        self.conn.assert_called_once_with("api.the-odds-api.com", timeout=15)
        conn.request.assert_called_once_with("GET", "/v4/sports?apiKey=" + DUMMY)
        response.getheader.side_effect = None
        response.getheader.return_value = ""
        with self.assertRaises(ValueError):
            k.probe(DUMMY)
        self.assertEqual(conn.close.call_count, 2)

    def test_reject_starter_at_install(self):
        with patch("builtins.open", MagicMock()), patch.object(k.getpass, "getpass", return_value=DUMMY), patch.object(k, "probe", return_value=SMALL):
            self.assertEqual(k.run(True), 2)
        self.assertFalse(k.RESEARCH.exists())

    def test_install(self):
        # For nonroot test runners emulate root ownership on the temporary
        # credential only. The production check itself always requires UID/GID 0.
        original = os.fstat
        def as_root(fd):
            st = original(fd)
            if k.RESEARCH.exists() and st.st_ino == k.RESEARCH.stat().st_ino:
                attrs = list(st)
                attrs[4:6] = [0, 0]
                return os.stat_result(attrs)
            return st
        fake = patch.object(os, "fstat", side_effect=as_root)
        fake.start()
        self.addCleanup(fake.stop)
        self.seed(k.EXISTING)
        with patch("builtins.open", MagicMock()), patch.object(k.getpass, "getpass", return_value=DUMMY + "x"), patch.object(k, "probe", side_effect=[SMALL, FIVE]):
            self.assertEqual(k.run(True), 0)
        self.assertEqual(k.read_key(k.RESEARCH), DUMMY + "x")
        self.assertEqual(k.read_key(k.EXISTING), DUMMY)
        self.assertEqual(stat.S_IMODE(k.RESEARCH.stat().st_mode), 0o600)
        self.assertNotIn(DUMMY, self.buffer.getvalue())
        self.assertEqual(json.loads(self.buffer.getvalue().splitlines()[-1])["status"], "READY_5M")
