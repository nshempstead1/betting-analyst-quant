import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from betting_analyst.paper_tracking import sync_codex_results, _load_jsonl, _append_jsonl


class TestPaperResults(unittest.TestCase):
    def test_verified_grades_withdrawal_tamper_and_replay(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            def put(name, row):
                path = root / "data" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(row))
                h = hashlib.sha256(path.read_bytes()).hexdigest()
                path.with_suffix(".receipt").write_text(json.dumps({"sha256": h}))
                return h

            for i, grade in enumerate(["WIN", "LOSS", "PUSH", "VOID", "WIN"]):
                iid = f"{i:064x}"
                x = dict(issuance_id=iid, price=.48, fee=.02, market_slug="test",
                         provider="codex", scheduled_start_utc="2026-12-22T21:00:00Z", paper_stake=10)
                _append_jsonl(root / "issued_plays.jsonl", [x])
                h = put(f"issues/{iid}.json", x)
                put(f"grades/{iid}.json", dict(issuance_id=iid, grade=grade, market_slug="test",
                    issue_sha256=h, graded_utc="2026-12-23T01:00:00Z"))
                if i == 0:
                    put(f"changes/{iid}/1.json", dict(issuance_id=iid, state="WITHDRAWN",
                                                     changed_utc="2026-12-22T20:45:00Z"))
                if i == 4:
                    (root / "data" / "grades" / (iid+".json")).write_text("{}")
            self.assertEqual(sync_codex_results(root, root), dict(events=5, errors=1))
            self.assertEqual(sync_codex_results(root, root), dict(events=0, errors=1))
            events = _load_jsonl(root / "play_events.jsonl")
            self.assertEqual(events[0]["event_type"], "WITHDRAWN")
            self.assertEqual([r["result"] for r in events[1:]], ["WON","LOST","PUSH","VOID"])
            self.assertEqual([r["paper_pnl"] for r in events[1:]], [10,-10,0,0])
