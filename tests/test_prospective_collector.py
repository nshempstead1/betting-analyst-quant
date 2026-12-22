"""Unit tests for isolated read-only append-only prospective holdout collector (Item 5)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from betting_analyst.prospective_collector import (
    append_immutable_jsonl,
    classify_horizon_bucket,
    main as collector_main,
)


class TestProspectiveCollector(unittest.TestCase):
    def test_horizon_bucket_classification(self) -> None:
        self.assertEqual(classify_horizon_bucket(-10.0), "POST_START")
        self.assertEqual(classify_horizon_bucket(240.0), "T-5m")
        self.assertEqual(classify_horizon_bucket(900.0), "T-15m")
        self.assertEqual(classify_horizon_bucket(3500.0), "T-1h")
        self.assertEqual(classify_horizon_bucket(21600.0), "T-6h")
        self.assertEqual(classify_horizon_bucket(86400.0), "T-24h")
        self.assertEqual(classify_horizon_bucket(200000.0, is_first_seen=True), "OPEN")
        self.assertEqual(classify_horizon_bucket(None), "UNKNOWN_START")

    def test_append_immutable_jsonl_never_overwrites(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "2026-12-22" / "odds.jsonl"
            n1 = append_immutable_jsonl(p, [{"id": 1, "ts": "2026-12-22T12:00:00Z"}])
            n2 = append_immutable_jsonl(p, [{"id": 2, "ts": "2026-12-22T13:00:00Z"}])
            self.assertEqual((n1, n2), (1, 1))
            lines = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([r["id"] for r in lines], [1, 2])

    def test_refuses_live_trading_env(self) -> None:
        with patch.dict(os.environ, {"POLYMARKET_LIVE_TRADING": "1"}):
            with self.assertRaises(RuntimeError):
                collector_main(["--skip-polymarket", "--skip-intel"])


if __name__ == "__main__":
    unittest.main()
