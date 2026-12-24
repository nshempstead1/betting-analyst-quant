"""Public synthetic fixtures only. No live files, remote calls or licensed data."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from betting_analyst.antigravity_v5 import historical_odds_2020_2025 as odds
from betting_analyst.antigravity_v5 import strategy_lab as lab
from betting_analyst.antigravity_v5.render_v5_report import render_v5_reports
from betting_analyst.replay_2025.universe_and_prices import _price_time_fields


WINDOW = "CONSENSUS_DLAB_T60M"
PRIMARY = "SPORTSBOOK_CLOSE_SIM"
RULE = dict(p_col="p_fund_shrink_w100", min_ev=0., odds_band="ALL",
            side_filter="BOTH", max_ev_cap=None)


def tick(gid="77", sport="NBA", window=WINDOW, quote="2025-05-03T22:59:00Z", **updates):
    q = dict(sport=sport, game_id=gid, price_regime=window, game_date="2025-05-03",
             revision_tag="synthetic-v3", quote_source="DiscoveryLab_Consensus",
             spread_home=-2.5, spread_home_odds=-110, spread_away_odds=-110,
             ml_home=-125, ml_away=110, total_line=210.5, over_odds=-110, under_odds=-110,
             **_price_time_fields(window, "2025-05-04T00:00:00Z", quote))
    return dict(q, **updates)


class TestDiscoveryReplay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "prices.parquet"
        self.enterContext(patch.object(odds, "CACHE_ROOT", Path(tmp.name)))
        self.today = pd.DataFrame([dict(game_id="77", game_date="2025-05-03",
                                        actual_margin=3., actual_total=216., home_win=1., x=0.)])

    def load(self, ticks, games=None, sport="NBA"):
        pd.DataFrame(ticks).to_parquet(self.path, index=False)
        return odds.load_multiyear_odds(sport, self.today if games is None else games, dlab_path=self.path)

    def test_current_evaluator_contract_with_canonical_and_legacy_labels(self):
        lines = self.load([tick(), tick("78"), tick("79", sport="NFL")])
        self.assertEqual(list(lines.price_regime), [WINDOW])
        self.assertEqual(lines.attrs["dlab_audit"]["join_exclusions"], {"UNMATCHED_ID":1})
        self.assertEqual(lines.loc[0, "quote_timing_provenance"], "PROVIDER_UPDATED_TS_ONLY")
        self.assertEqual(lines.loc[0, "decision_timestamp_utc"], "2025-05-03T23:00:00Z")
        self.assertAlmostEqual(lines.loc[0, "p_spread_home_novig"], .5)
        legacy = tick()
        legacy["price_regime"] = "DISCOVERY_LAB_T60M"
        self.assertEqual(list(self.load([legacy]).price_regime), [WINDOW])

    def test_ambiguous_missing_mismatched_and_future_never_attach(self):
        for games in (pd.concat([self.today, self.today]), self.today.assign(game_date="2026-05-03"),
                      self.today.assign(game_date="2025-05-01")):
            lines = self.load([tick()], games)
            self.assertTrue(lines.empty)
            self.assertEqual(lines.attrs["dlab_audit"]["blocker"], "NO_MATCHED_EVENTS")
        lines = odds.load_multiyear_odds("NBA", self.today, dlab_path=self.path.with_suffix(".missing"))
        self.assertEqual(lines.attrs["dlab_audit"]["blocker"], "MISSING_SOURCE")

    def test_nhl_id_mapping_and_alias_collision(self):
        games = self.today.assign(game_id="2024_20600")
        row = tick("2024020600", "NHL", total_line=5.5, spread_home=-1.5)
        self.assertEqual(self.load([row], games, "NHL").iloc[0].game_id, "2024_20600")
        self.assertTrue(self.load([row, dict(row, game_id="2024_20600")], games, "NHL").empty)

    def test_earlier_day_decision_cannot_use_daily_game_state(self):
        early = "CONSENSUS_DLAB_T24H"
        table = self.load([tick(window=early, quote="2025-05-02T23:57:00Z")])
        result = lab._reprice_dlab(self.today, table, None, ([], [], []), "ML", PRIMARY, early, RULE)
        self.assertEqual(result["status"], "NEEDS_EARLIER_FEATURE_SNAPSHOT")
        self.assertEqual(result["earlier_day_exclusions"], 1)
        self.assertFalse(result["validated_for_profitability"])

    def test_same_game_moved_line_recomputed_and_close_never_copied(self):
        # Keep all historical fits identical. The two target lines imply opposite sides.
        prior = pd.DataFrame(dict(game_id=[str(i+100) for i in range(160)],
                                  game_date="2024-12-01", x=np.zeros(160),
                                  actual_margin=[-8.,8.]*80, actual_total=[194.,226.]*80,
                                  home_win=[0.,1.]*80))
        history = pd.concat([prior, self.today], ignore_index=True)
        history["total_line"] = 999.  # Must never shadow the actual target quote.
        quotes = self.load([tick(total_line=180.5)])
        other = self.load([tick(total_line=240.5)])
        primary = quotes.assign(price_regime=PRIMARY, total_line=200.5)
        tr = lab._prepare_market_table(self.today, primary, PRIMARY, "TOTAL")
        simulated = lab.simulate_strategy
        with patch.object(lab, "simulate_strategy", wraps=simulated) as sim:
            for table in (quotes, other):
                r = lab._reprice_dlab(history, table, tr, (["x"], [], []), "TOTAL",
                                      PRIMARY, WINDOW, RULE)
                self.assertEqual(r["status"], "DESCRIPTIVE_ONLY")
                self.assertEqual(r["n_matched_games"], 1)
                self.assertFalse(r["validated_for_profitability"])
            a,b = [c.args[0].iloc[0] for c in sim.call_args_list]
        self.assertLess(b.p_fund, .2)
        self.assertGreater(a.p_fund, .8)
        self.assertEqual((a.line_val, b.line_val), (180.5, 240.5))
        self.assertEqual((a.y_bin, b.y_bin), (1., 0.))
        self.assertEqual((a.v5_line_move_total, b.v5_line_move_total), (0., 0.))

    def test_dlab_cannot_be_a_2024_selection_window(self):
        df = lab._prepare_market_table(self.today, self.load([tick()]), WINDOW, "ML")
        with self.assertRaises(ValueError):
            lab._generate_model_predictions_for_period(self.today, df, [], [], [], "ML",
                                                        PRIMARY, 2024, evaluation_frame=df)

    def test_summary_and_report_disclose_missing_windows_and_empty_replay(self):
        self.load([tick()])
        tmp = self.path.parent
        out = tmp / "isolated"
        bundle = dict(df=self.today, fundamental_features=["x"], inefficiency_features=[],
                      compact_situational_features=[], dropped_unverified_features=[])
        with patch.object(lab, "build_v5_sport_dataset", return_value=bundle), \
                patch.dict(lab.os.environ, {"QUANT_V5_DLAB_PRICES": str(self.path)}):
            result = lab.run_sport_v5_strategy_lab("NBA", out_root=out)
            with self.assertRaises(FileExistsError):
                lab.run_sport_v5_strategy_lab("NBA", out_root=out)
        audit = result["dlab_audit"]
        self.assertIn("CONSENSUS_DLAB_T24H", audit["missing_windows"])
        self.assertEqual(audit["matched_games"], 1)
        self.assertEqual(audit["matched_observed_rows"], 0)
        self.assertFalse(result["strategy_cells"])
        summary = render_v5_reports(out, tmp / "eval", tmp / "cfg")
        self.assertEqual(summary["dlab_audit"]["NBA"], audit)
        report = (tmp / "ANTIGRAVITY_V5_STRATEGY_LAB_REPORT.md").read_text()
        self.assertIn("| NBA | NO_PRIMARY_TRAINING_WINDOWS | 1 | 1 | 1 | 1 | 0 |", report)
        self.assertNotIn("Verified Zero Feature Leakage", report)
        self.assertEqual(json.loads((out / "v5_strategy_lab_nba.json").read_text())["dlab_audit"], audit)
