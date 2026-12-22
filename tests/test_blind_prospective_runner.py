"""Unit tests for evaluator-controlled blind prospective inference runner (BLK-007)."""

from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from betting_analyst.blind_prospective_runner import (
    parse_antigravity_arena_snapshot,
    parse_claude_prospective_csv,
    parse_codex_predictions_csv,
    run_evaluator_blind_inference,
    seal_blind_forecasts,
    validate_blind_forecast_row,
)


class TestBlindProspectiveRunner(unittest.TestCase):
    def test_rejects_post_start_and_future_feature_contamination(self) -> None:
        base = {
            "provider": "codex",
            "model_version": "codex_nhl_full_3.1.0",
            "sport": "NHL",
            "game_id": "2026020590",
            "home_team": "TBL",
            "away_team": "STL",
            "p_home": 0.588,
            "scheduled_start_utc": "2026-12-23T00:00:00Z",
            "prediction_utc": "2026-12-22T20:25:00Z",
            "feature_availability_utc": "2026-12-22T20:24:00Z",
        }
        self.assertEqual(validate_blind_forecast_row(base), (True, None))

        post_start = dict(base, prediction_utc="2026-12-23T00:00:00Z")
        self.assertEqual(validate_blind_forecast_row(post_start), (False, "post_start_contamination"))

        future_feat = dict(base, feature_availability_utc="2026-12-22T20:30:00Z")
        self.assertEqual(validate_blind_forecast_row(future_feat), (False, "future_feature_availability_utc"))

        bad_prob = dict(base, p_home=1.05)
        self.assertEqual(validate_blind_forecast_row(bad_prob), (False, "p_home_out_of_bounds"))

    def test_seal_is_idempotent_and_quarantines_invalid_rows(self) -> None:
        rows = [
            {
                "provider": "claude_code",
                "developer": "claude_code",
                "model_version": "nhl_fundamental_v3.0",
                "sport": "NHL",
                "game_id": "2026020590",
                "game_date": "2026-12-22",
                "home_team": "TBL",
                "away_team": "STL",
                "p_home": 0.677853,
                "scheduled_start_utc": "2026-12-23T00:00:00Z",
                "prediction_utc": "2026-12-22T19:26:08Z",
                "feature_availability_utc": "2026-12-22T19:25:47Z",
            },
            {
                "provider": "claude_code",
                "developer": "claude_code",
                "model_version": "nhl_fundamental_v3.0",
                "sport": "NHL",
                "game_id": "2026020599",
                "game_date": "2026-12-22",
                "home_team": "NYR",
                "away_team": "NJD",
                "p_home": 0.51,
                "scheduled_start_utc": "2026-12-22T19:00:00Z",
                "prediction_utc": "2026-12-22T19:26:08Z",  # post-start!
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            res1 = seal_blind_forecasts(rows, holdout_root=root, date_tag="2026-12-22")
            self.assertEqual(res1["accepted_new"], 1)
            self.assertEqual(res1["quarantined_new"], 1)
            self.assertTrue(pathlib.Path(res1["checksums_path"]).exists())

            # Re-sealing identical rows must not duplicate accepted records
            res2 = seal_blind_forecasts(rows[:1], holdout_root=root, date_tag="2026-12-22")
            self.assertEqual(res2["accepted_new"], 0)
            self.assertEqual(res2["skipped_duplicate"], 1)
            self.assertEqual(res2["total_sealed_records"], 1)

    def test_parsers_and_refuses_live_trading_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            codex_csv = root / "codex.csv"
            codex_csv.write_text(
                "game_id,game_date,home_team,away_team,model_version,p_home,pred_margin,pred_total,open_p_home,"
                "scheduled_start_utc,prediction_utc,feature_availability_utc,data_cutoff_utc,model_sha256\n"
                "2026020590,2026-12-22,TBL,STL,codex_nhl_full_3.1.0,0.5882,0.64,6.18,0.657,"
                "2026-12-23T00:00:00+00:00,2026-12-22T20:25:34+00:00,2026-12-22T20:24:27+00:00,2026-12-22T20:24:27+00:00,abc123\n",
                encoding="utf-8",
            )
            c_rows = parse_codex_predictions_csv(codex_csv, "NHL")
            self.assertEqual(len(c_rows), 1)
            self.assertEqual(c_rows[0]["scheduled_start_utc"], "2026-12-23T00:00:00Z")

            claude_csv = root / "claude.csv"
            claude_csv.write_text(
                "game_id,game_date,home_team,away_team,developer,model_version,p_home,pred_margin,pred_total,"
                "scheduled_start_utc,prediction_utc,feature_availability_utc,data_cutoff_utc,verification_tier,model_sha256\n"
                "2026020590,2026-12-22,TBL,STL,claude_code,nhl_fundamental_v3.0,0.6778,1.14,6.54,"
                "2026-12-23T00:00:00Z,2026-12-22T19:26:08Z,2026-12-22T19:25:47Z,2026-12-22T03:00:00Z,TIMESTAMP_VERIFIED_PROSPECTIVE,def456\n",
                encoding="utf-8",
            )
            cl_rows = parse_claude_prospective_csv(claude_csv, "NHL")
            self.assertEqual(len(cl_rows), 1)
            self.assertEqual(cl_rows[0]["provider"], "claude_code")

            arena = root / "arena.json"
            arena.write_text(
                json.dumps(
                    {
                        "generated_utc": "2026-12-22T18:18:38Z",
                        "consensus_board": [
                            {
                                "sport": "NHL",
                                "event_slug": "nhl-stl-tb-2026-12-22",
                                "event_date": "2026-12-22",
                                "start_time": "2026-12-23T00:00:00Z",
                                "market_type": "ML",
                                "matchup": "STL @ TBL",
                                "selection": "STL ML (YES)",
                                "models": {
                                    "antigravity": {
                                        "prob": 0.35,
                                        "forecast_utc": "2026-12-22T18:00:00Z",
                                        "version": "nhl_v8",
                                    }
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ag_rows = parse_antigravity_arena_snapshot(arena)
            self.assertEqual(len(ag_rows), 1)
            self.assertAlmostEqual(ag_rows[0]["p_home"], 0.65, places=5)

            with patch.dict(os.environ, {"POLYMARKET_LIVE_TRADING": "1"}):
                with self.assertRaises(RuntimeError):
                    run_evaluator_blind_inference(date_tag="2026-12-22", holdout_root=root, invoke_runners=False)


if __name__ == "__main__":
    unittest.main()
