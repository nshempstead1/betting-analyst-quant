"""Offline end-to-end coverage of the rebuilt historical replay."""
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from betting_analyst.antigravity_v4.run_v42_iterative_suite import replay_features
from betting_analyst.replay_2025.evaluate_timing_repaired_2025 import run_timing_repaired_evaluation
from betting_analyst.replay_2025.universe_and_prices import _price_time_fields
from betting_analyst.replay_2025.render_timing_repaired_reports import render_comparison


class TestReplayEvidence(unittest.TestCase):
    def setUp(self):
        project = tempfile.TemporaryDirectory()
        self.addCleanup(project.cleanup)
        self.base = Path(project.name)
        self.out = self.base / "v3"
        self.out.mkdir()
        self.archive = self.base / "archive"
        self.archive.mkdir()
        self.horizon = "CONSENSUS_DLAB_T24H"
        self.sched = "2025-11-10T18:00:00Z"
        self.before = "2025-11-09T17:55:00Z"
        self.games = [dict(sport="NFL", game_id=k, game_date="2025-11-10",
                           scheduled_start_utc=self.sched, actual_total=30, actual_margin=4,
                           calendar_month="2025-11", season_label=2025, home_win=1, is_tie=False)
                      for k in ("A", "B", "C")]
        self.prices = [dict(_price_time_fields(self.horizon, self.sched, self.before, self.before),
                            sport="NFL", game_id=k, price_regime=self.horizon, revision_tag="fixture",
                            quote_source="fixture", ml_home=100, ml_away=-110, spread_home=None, total_line=None)
                       for k in ("A", "B", "C")]
        self.row = dict(sport="NFL", game_id="A", model_family="FUNDAMENTAL", p_home=0.7,
                        pred_margin=None, pred_margin_sigma=None, pred_total=None, pred_total_sigma=None,
                        train_label_cutoff_utc=self.before, calibration_cutoff_utc=self.before,
                        max_feature_availability_utc=self.before, uses_closing_odds_input=False,
                        uses_opening_odds_input=False, same_day_feature_unverified=False,
                        data_revised_after_decision=False, price_regime=self.horizon,
                        timing_provenance="SOURCE_TIMESTAMPS", model_sha256="a"*64,
                        timing_evidence_sha256="b"*64, input_release_id="fixture1")

    def submit(self, owner, *rows):
        folder = self.out / "refits" / owner
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([dict(self.row, agent=owner, model_version=owner+"_rebuild") | row
                      for row in rows]).to_parquet(folder / "games.parquet", index=False)
        (folder / "games.receipt.json").write_text(json.dumps(dict(
            assignment="REPLAY-2025-02", agent=owner, predictions=len(rows), code_commit="c"*40,
            input_release_id="fixture1",
            forecast_sha256=hashlib.sha256((folder / "games.parquet").read_bytes()).hexdigest())))

    def run_fixture(self):
        pd.DataFrame(self.games).to_parquet(self.out / "universe_2025.parquet", index=False)
        pd.DataFrame(self.prices).to_parquet(self.out / "prices_2025.parquet", index=False)
        return run_timing_repaired_evaluation(archive=self.archive, revised=self.base/"revised",
                                              out=self.out, rebuild_prices=False)

    def test_refits_same_games_before_selection(self):
        self.submit("antigravity", {}, {"game_id": "B"})
        self.submit("claude", {"p_home": 0.50}, {"game_id": "C"})
        self.submit("codex", {}, {"game_id": "B"}, {"game_id": "C"})
        report = self.run_fixture()
        rows = report["matched_3agent_timing_repaired"]
        self.assertEqual({x["agent"]: (x["n_matched"], x["plays"]) for x in rows},
                         {"antigravity": (1, 1), "claude": (1, 0), "codex": (1, 1)})
        self.assertEqual(report["timing_audit"]["timing_classification_counts"],
                         {"VERIFIED_DECISION_TIME": 7})
        table = pd.read_csv(self.out / "timing_repaired_2025_betting.csv")
        self.assertIn("Matched rebuilds", render_comparison(report, table))

    def test_rows_with_late_features_or_closing_odds_never_graded(self):
        self.submit("antigravity", {"max_feature_availability_utc": "2025-11-09T18:00:01Z"},
                    {"game_id": "B", "uses_closing_odds_input": True},
                    {"game_id": "C", "calibration_cutoff_utc": "2025-11-09T18:00:00Z"})
        result = self.run_fixture()
        self.assertEqual(result["timing_audit"]["timing_classification_counts"], {
            "FEATURE_AFTER_DECISION_REJECTED": 1, "CLOSING_INPUT_CONTAMINATION_REJECTED": 1,
            "LATER_TRAINED_WEIGHTS_REJECTED": 1})
        self.assertTrue(pd.read_parquet(self.out / "plays_2025_timing_repaired.parquet").empty)
        with gzip.open(self.out / "decision_audit.jsonl.gz", "rt") as evidence:
            self.assertEqual([json.loads(line)["validated_for_profitability"] for line in evidence],
                             [False] * 3)

    def test_legacy_and_missing_provenance_never_fill_a_peer_slot(self):
        self.submit("claude", {})
        self.submit("codex", {"train_label_cutoff_utc": None})
        pd.DataFrame([dict(self.row, agent="antigravity", model_version=mv, p_home=0.98)
                      for mv in ("ag_v4_1_fundamental_v4.1", "ag_v4_2_fundamental_v4.2")]).to_parquet(
                          self.archive / "forecasts_2025_all.parquet")
        result = self.run_fixture()
        self.assertFalse(result["matched_3agent_timing_repaired"])
        self.assertEqual(result["timing_audit"]["timing_classification_counts"]["UNVERIFIED_FEATURE_TIMING"], 3)
        gate = result["v42_vs_v41_preregistered_gate"][0]
        self.assertEqual(gate["gate_verdict"], "INCONCLUSIVE")
        self.assertIsNone(gate["roi_v42_pct"])

    def test_no_horizon_substitution_or_duplicate_selection(self):
        self.submit("claude", {}, {"game_id": "B", "price_regime": "CONSENSUS_DLAB_T5M"})
        audit = self.run_fixture()["timing_audit"]
        self.assertEqual(audit["total_forecast_price_pairs_audited"], 1)
        self.assertEqual(audit["unpriced_forecasts"], 1)
        self.submit("claude", {}, {})
        with self.assertRaisesRegex(ValueError, "Duplicate forecast"):
            self.run_fixture()

    def test_missing_or_tampered_owner_receipt_stops_comparison(self):
        self.submit("codex", {})
        metadata = self.out / "refits/codex/games.receipt.json"
        receipt = json.loads(metadata.read_text())
        metadata.unlink()
        with self.assertRaisesRegex(ValueError, "Missing owner receipt"):
            self.run_fixture()
        receipt["forecast_sha256"] = "0"*64
        metadata.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "Invalid owner receipt"):
            self.run_fixture()

    def test_date_only_codex_and_original_v42_are_descriptive_even_with_valid_looking_times(self):
        old = self.base / "v42_replay_2025"
        old.mkdir()
        pd.DataFrame([dict(self.row, agent="antigravity", model_version="ag_v4_2_fundamental_v4.2")]).to_parquet(
            old / "v42_cy2025_nfl.parquet")
        recon = self.out / "reconstructions/codex/NFL"
        recon.mkdir(parents=True)
        pd.DataFrame([dict(self.row, agent="codex", model_version="codex_nfl_fundamental_U02_CY2025_refit")]).to_parquet(
            recon / "forecasts.parquet")
        result = self.run_fixture()
        self.assertEqual(result["timing_audit"]["timing_classification_counts"], {"UNVERIFIED_FEATURE_TIMING": 2})
        self.assertEqual(len(result["master_accuracy"]), 2)
        self.assertFalse(result["matched_3agent_timing_repaired"])

    def test_refuse_a_legacy_synthetic_close(self):
        self.submit("codex", {})
        for price in self.prices:
            del price["price_timing_version"]
        with self.assertRaisesRegex(ValueError, "Rebuild prices"):
            self.run_fixture()

    def test_nfl_refit_removes_current_weather_and_starter_information(self):
        features = ["wind_val", "temp_val", "h_qb_change", "a_qb_change", "is_dome",
                    "wind_x_pass_rate", "v42_nfl_is_dome", "v42_nfl_temp_f", "v42_nfl_wind_mph",
                    "v42_nfl_is_windy", "v42_nfl_is_cold", "v42_nfl_snap_cont_diff"]
        self.assertEqual(replay_features("NFL", features), ["v42_nfl_snap_cont_diff"])
