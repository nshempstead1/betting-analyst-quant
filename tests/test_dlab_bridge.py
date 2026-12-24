"""All inputs are synthetic, including every timestamp and market."""

from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from betting_analyst.antigravity_v5.dlab_bridge import COLUMNS, is_dlab, main, read_dlab_prices
from betting_analyst.replay_2025.timing_contract import (
    HORIZON_LEAD_MINUTES, HORIZON_MAX_STALENESS_MINUTES,
)


START = datetime(2025, 5, 4, 1, 0, tzinfo=timezone.utc)


def tick(label="CONSENSUS_DLAB_T60M", **changes):
    data = dict(sport="NBA", game_id="4010", game_date="2025-05-03", price_regime=label,
                scheduled_start_utc=START.isoformat(),
                quote_timestamp_utc="2025-05-03T23:40:00Z",
                quote_source="dlab_v2/pregame_odds_line_movement (Consensus)",
                revision_tag="synthetic", ml_home=-130, ml_away=110)
    return {**data, **changes}


class TestDLabBridge(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "prices.parquet"

    def read(self, *rows):
        pd.DataFrame(rows).to_parquet(self.src, index=False)
        return read_dlab_prices(self.src, "NBA")

    def command(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["--source", str(self.src), *args])
        return code, json.loads(buf.getvalue())

    def test_freshness_boundary_and_aliases(self):
        rows = []
        for regime, lead in HORIZON_LEAD_MINUTES.items():
            if not regime.startswith("CONSENSUS_DLAB_"):
                continue
            legacy = regime.replace("CONSENSUS_DLAB_", "DISCOVERY_LAB_")
            self.assertTrue(is_dlab(legacy))
            self.assertTrue(is_dlab(regime))
            earliest = START - timedelta(minutes=lead + HORIZON_MAX_STALENESS_MINUTES[regime])
            rows.append(tick(legacy, quote_timestamp_utc=earliest.isoformat()))
            rows.append(tick(regime, game_id="stale",
                             quote_timestamp_utc=(earliest - timedelta(microseconds=1)).isoformat()))
        rows.extend([tick("SPORTSBOOK_OPEN_SIM"), tick("CONSENSUS_DLAB_T99M"), tick(sport="NHL")])
        frame, info = self.read(*rows)
        self.assertEqual(info["rows"], 6)
        self.assertEqual(info["provider_only_rows"], 6)
        self.assertEqual(info["excluded"], {"STALE_QUOTE_EXCLUDED": 6, "UNKNOWN_HORIZON_REJECTED": 1})
        self.assertTrue(frame.price_regime.str.startswith("CONSENSUS_DLAB_").all())
        self.assertTrue(frame.quote_timing_status.eq("UNVERIFIED_QUOTE_TIMING").all())
        self.assertTrue(frame.observation_timestamp_utc.isna().all())
        self.assertFalse(is_dlab("DISCOVERY_LAB_T99M"))
        self.assertFalse(is_dlab(None))

    def test_time_mismatches_rejected_and_independent_observation_retained(self):
        bad = [
            {"scheduled_start_utc": None}, {"quote_timestamp_utc": None},
            {"scheduled_start_utc": "2025-05-04T01:00:00"},
            {"quote_timestamp_utc": "2025-05-04T00:00:00.000001Z"},
            {"quote_timestamp_utc": START.isoformat()},
            {"observation_timestamp_utc": "2025-05-03T23:39:00Z"},
            {"observation_timestamp_utc": "2025-05-04T00:00:01Z"},
            {"observation_timestamp_utc": "2025-05-03"},
            {"decision_timestamp_utc": "2025-05-03T23:58:00Z"},
            {"game_date": "2025-05-04"},
            {"game_date": "2026-05-03", "scheduled_start_utc": "2026-05-04T01:00:00Z",
             "quote_timestamp_utc": "2026-05-04T00:00:00Z"},
            {"quote_timing_status": "QUOTE_TIMING_OK"},
            {"source_created_utc": "2025-05-04T00:00:00Z"},
        ]
        valid = tick(observation_timestamp_utc="2025-05-03T20:00:00-04:00")
        frame, info = self.read(valid, *(tick(game_id=str(i), **t) for i, t in enumerate(bad)))
        self.assertEqual(sum(info["excluded"].values()), len(bad))
        self.assertEqual(frame.game_id.tolist(), ["4010"])
        self.assertEqual(frame.iloc[0].quote_timing_status, "QUOTE_TIMING_OK")
        self.assertEqual(frame.iloc[0].quote_age_minutes, 20.0)
        self.assertEqual(frame.iloc[0].decision_timestamp_utc, "2025-05-04T00:00:00Z")
        self.assertEqual(info["provider_only_rows"], 0)

    def test_conflicts_quarantined_exact_copies_deduplicated(self):
        frame, info = self.read(
            tick(), tick("DISCOVERY_LAB_T60M"),
            tick(game_id="2"), tick("DISCOVERY_LAB_T60M", game_id="2", ml_home=-150),
            tick(game_id="3"), tick("CONSENSUS_DLAB_T15M", game_id="3",
                                    scheduled_start_utc="2025-05-04T01:04:00Z"),
        )
        self.assertEqual(frame.game_id.tolist(), ["4010"])
        self.assertEqual(info["excluded"], {"CONFLICTING_QUOTES": 4})
        self.assertEqual(info["duplicates"], 1)

    def test_partial_market_does_not_remove_valid_sibling(self):
        frame, info = self.read(
            tick(ml_home=100, ml_away=120, spread_home=-3.5, spread_home_odds=-110,
                 spread_away_odds=-110, total_line=105, over_odds=-110, under_odds=-110),
            tick(game_id="bad", ml_away=None, spread_home=4.25,
                 spread_home_odds=-110, spread_away_odds=-110),
        )
        self.assertEqual(info["excluded"], {"NO_VALID_MARKET": 1})
        self.assertEqual(frame.iloc[0].spread_home, -3.5)
        self.assertTrue(frame[["ml_home", "ml_away", "total_line", "over_odds"]].isna().all().all())

    def test_missing_denied_malformed_or_no_eligible_prices(self):
        self.assertEqual(read_dlab_prices(self.src, "NFL")[1]["blocker"], "MISSING_SOURCE")
        with patch.object(Path, "open", side_effect=PermissionError):
            self.assertEqual(read_dlab_prices(self.src, "NBA")[1]["blocker"], "PERMISSION_DENIED")
        self.src.write_bytes(b"invalid")
        self.assertEqual(read_dlab_prices(self.src, "NBA")[1]["blocker"], "READ_ERROR")
        invalid = tick()
        del invalid["quote_timestamp_utc"]
        frame, info = self.read(invalid)
        self.assertEqual(info["blocker"], "SCHEMA_MISMATCH")
        self.assertIn("quote_timestamp_utc", info["missing_columns"])
        self.assertTrue(frame.empty)

        self.assertEqual(tuple(frame.columns), COLUMNS)
        _, empty = self.read(tick("SPORTSBOOK_CLOSE_SIM"))
        self.assertEqual(empty["blocker"], "NO_ELIGIBLE_ROWS")
        out = self.src.with_name("empty.parquet")
        code, result = self.command("--output", str(out))
        self.assertNotEqual(code, 0)
        self.assertFalse(result["exported"])
        self.assertFalse(out.exists())

    def test_separate_2026_projection_requires_release_and_elapsed_cutoff(self):
        extra = tick(game_id="T", game_date="2026-01-07",
                     scheduled_start_utc="2026-01-08T01:00:00Z",
                     quote_timestamp_utc="2026-01-07T23:40:00Z")
        self.read(extra, dict(extra, game_id="T2", revision_tag=None),
                  dict(extra, game_id="T3", revision_tag="sportsdataio_trial"))
        self.assertTrue(read_dlab_prices(self.src, "NBA")[0].empty)
        values, report = read_dlab_prices(self.src, "NBA", as_of_2026="2026-01-09T12:00:00Z")
        self.assertEqual(list(values.game_id), ["T"])
        self.assertEqual(report["excluded"], {"MISSING_DISCOVERY_RELEASE":1, "FORBIDDEN_SOURCE":1})
        self.assertTrue(read_dlab_prices(self.src, "NBA", as_of_2026="2026-01-07T22:00:00Z")[0].empty)
        self.assertEqual(read_dlab_prices(self.src, "NBA", as_of_2026="2026-01-09")[1]["blocker"],
                         "INVALID_2026_EXTRACTION")

    def test_forbidden_source_stops_before_any_file_read(self):
        with patch.object(Path, "open", side_effect=AssertionError("forbidden read")):
            for folder in ("sportsdataio_trial", "prospective_holdout", "eval_submissions"):
                _, info = read_dlab_prices(self.src.parent / folder / "prices.parquet", "NBA")
                self.assertEqual(info["blocker"], "FORBIDDEN_SOURCE")

    def test_export_drops_extra_fields_and_fails_closed_on_overwrite(self):
        out = self.src.with_name("out.parquet")
        self.read(tick(home_score=117, away_score=100, actual_margin=17, home_win=1,
                       p_home=0.9, p_home_novig=0.9, custom_name="never-export"))
        code, info = self.command("--output", str(out), "--sport", "NBA")
        self.assertEqual(code, 0)
        self.assertTrue(info["exported"])
        self.assertEqual(out.stat().st_mode & 0o777, 0o600)
        self.assertNotIn(b"never-export", out.read_bytes())
        frame = pd.read_parquet(out)
        self.assertEqual(tuple(frame.columns), COLUMNS)
        self.assertNotIn("p_home", frame)
        self.assertNotIn("actual_margin", frame)
        self.assertNotEqual(frame.iloc[0].p_home_novig, 0.9)
        reread, _ = read_dlab_prices(out, "NBA")
        pd.testing.assert_frame_equal(frame, reread)
        original = out.read_bytes()
        code, info = self.command("--output", str(out))
        self.assertNotEqual(code, 0)
        self.assertFalse(info["exported"])
        self.assertEqual(out.read_bytes(), original)
