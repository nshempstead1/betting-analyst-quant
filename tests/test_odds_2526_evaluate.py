"""Unit & integrity regression tests for ODDS-2526-01 matched 3-agent evaluator."""

from __future__ import annotations

import json
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import odds_2526_evaluate_3agent as ev  # noqa: E402


def _write_synthetic_release(root: Path, *, tamper_sha: bool = False, bad_date: bool = False, bad_clock: bool = False, exchange_leak: bool = False) -> Path:
    rel = root / "rel_test"
    rel.mkdir(parents=True, exist_ok=True)
    start_25 = "2025-10-12T20:00:00Z"
    start_26 = "2026-12-22T01:00:00Z" if bad_date else "2026-10-11T20:00:00Z"
    upd_25 = "2025-10-12T19:56:00Z" if bad_clock else "2025-10-12T18:55:00Z"
    q25 = pd.DataFrame(
        [
            {
                "sport": "NFL", "event_id": "evt_25_1", "home_team": "Kansas City Chiefs", "away_team": "Buffalo Bills",
                "scheduled_start_utc": start_25, "requested_time_utc": "2025-10-12T19:00:00Z",
                "snapshot_time_utc": "2025-10-12T18:58:00Z", "bookmaker_update_time_utc": upd_25,
                "bookmaker_key": "pinnacle", "market": "h2h", "line": None,
                "side_a_label": "Kansas City Chiefs", "side_b_label": "Buffalo Bills",
                "side_a_decimal": 1.85, "side_b_decimal": 2.05, "is_pregame_valid": True, "is_stale": False,
            },
            {
                "sport": "NFL", "event_id": "evt_25_1", "home_team": "Kansas City Chiefs", "away_team": "Buffalo Bills",
                "scheduled_start_utc": start_25, "requested_time_utc": "2025-10-12T19:55:00Z",
                "snapshot_time_utc": "2025-10-12T19:54:00Z", "bookmaker_update_time_utc": "2025-10-12T19:53:00Z",
                "bookmaker_key": "pinnacle", "market": "h2h", "line": None,
                "side_a_label": "Kansas City Chiefs", "side_b_label": "Buffalo Bills",
                "side_a_decimal": 1.80, "side_b_decimal": 2.12, "is_pregame_valid": True, "is_stale": False,
            },
            {
                "sport": "NFL", "event_id": "evt_25_1", "home_team": "Kansas City Chiefs", "away_team": "Buffalo Bills",
                "scheduled_start_utc": start_25, "requested_time_utc": "2025-10-12T19:00:00Z",
                "snapshot_time_utc": "2025-10-12T18:58:00Z", "bookmaker_update_time_utc": "2025-10-12T18:55:00Z",
                "bookmaker_key": "fanduel", "market": "spreads", "line": -3.0,
                "side_a_label": "Kansas City Chiefs", "side_b_label": "Buffalo Bills",
                "side_a_decimal": 1.91, "side_b_decimal": 1.91, "is_pregame_valid": True, "is_stale": False,
            },
        ]
    )
    q26 = pd.DataFrame(
        [
            {
                "sport": "NFL", "event_id": "evt_26_1", "home_team": "Kansas City Chiefs", "away_team": "Buffalo Bills",
                "scheduled_start_utc": start_26, "requested_time_utc": "2026-10-11T19:00:00Z",
                "snapshot_time_utc": "2026-10-11T18:58:00Z", "bookmaker_update_time_utc": "2026-10-11T18:55:00Z",
                "bookmaker_key": "pinnacle", "market": "h2h", "line": None,
                "side_a_label": "Kansas City Chiefs", "side_b_label": "Buffalo Bills",
                "side_a_decimal": 1.95, "side_b_decimal": 1.95, "is_pregame_valid": True, "is_stale": False,
            }
        ]
    )
    sb_books = ["pinnacle", "kalshi"] if exchange_leak else ["pinnacle"]
    c25 = pd.DataFrame(
        [
            {
                "sport": "NFL", "event_id": "evt_25_1", "scheduled_start_utc": start_25,
                "requested_time_utc": "2025-10-12T19:00:00Z", "market": "h2h", "line": None,
                "sportsbook_n_books": 1, "sportsbook_books": sb_books, "exchange_books": [],
                "sportsbook_consensus_side_a_novig_prob": 0.525, "sportsbook_consensus_side_b_novig_prob": 0.475,
            },
            {
                "sport": "NFL", "event_id": "evt_25_1", "scheduled_start_utc": start_25,
                "requested_time_utc": "2025-10-12T19:55:00Z", "market": "h2h", "line": None,
                "sportsbook_n_books": 1, "sportsbook_books": ["pinnacle"], "exchange_books": [],
                "sportsbook_consensus_side_a_novig_prob": 0.545, "sportsbook_consensus_side_b_novig_prob": 0.455,
            },
            {
                "sport": "NFL", "event_id": "evt_25_1", "scheduled_start_utc": start_25,
                "requested_time_utc": "2025-10-12T19:00:00Z", "market": "spreads", "line": -3.0,
                "sportsbook_n_books": 1, "sportsbook_books": ["fanduel"], "exchange_books": [],
                "sportsbook_consensus_side_a_novig_prob": 0.50, "sportsbook_consensus_side_b_novig_prob": 0.50,
            },
        ]
    )
    c26 = pd.DataFrame(
        [
            {
                "sport": "NFL", "event_id": "evt_26_1", "scheduled_start_utc": start_26,
                "requested_time_utc": "2026-10-11T19:00:00Z", "market": "h2h", "line": None,
                "sportsbook_n_books": 1, "sportsbook_books": ["pinnacle"], "exchange_books": [],
                "sportsbook_consensus_side_a_novig_prob": 0.50, "sportsbook_consensus_side_b_novig_prob": 0.50,
            }
        ]
    )
    files = {
        "odds_v4_quotes_2025.parquet": q25,
        "odds_v4_quotes_2026.parquet": q26,
        "odds_v4_consensus_2025.parquet": c25,
        "odds_v4_consensus_2026.parquet": c26,
    }
    arts = {}
    for fn, df in files.items():
        fp = rel / fn
        df.to_parquet(fp, index=False)
        arts[fn] = {"path": str(fp), "sha256": "0" * 64 if (tamper_sha and fn == "odds_v4_quotes_2025.parquet") else ev.sha256_file(fp)}
    mf = rel / "MANIFEST.json"
    mf.write_text(json.dumps({"release_id": "test_rel_001", "artifacts": arts}), encoding="utf-8")
    return mf


class TestOdds2526Evaluate(unittest.TestCase):
    def test_release_integrity_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mf_ok = _write_synthetic_release(root / "ok")
            manifest, qdf, cdf = ev.verify_and_load_release(mf_ok)
            self.assertEqual(manifest["release_id"], "test_rel_001")
            self.assertEqual(len(qdf), 4)
            self.assertEqual(len(cdf), 4)

            with self.assertRaises(ValueError):
                ev.verify_and_load_release(_write_synthetic_release(root / "sha", tamper_sha=True))
            with self.assertRaises(ValueError):
                ev.verify_and_load_release(_write_synthetic_release(root / "date", bad_date=True))
            with self.assertRaises(ValueError):
                ev.verify_and_load_release(_write_synthetic_release(root / "clk", bad_clock=True))
            with self.assertRaises(ValueError):
                ev.verify_and_load_release(_write_synthetic_release(root / "exch", exchange_leak=True))

    def test_horizon_classification_and_team_aliases(self) -> None:
        st = "2025-10-12T20:00:00Z"
        self.assertEqual(ev.classify_horizon("2025-10-11T20:00:00Z", st), "24h")
        self.assertEqual(ev.classify_horizon("2025-10-12T14:00:00Z", st), "6h")
        self.assertEqual(ev.classify_horizon("2025-10-12T19:00:00Z", st), "60m")
        self.assertEqual(ev.classify_horizon("2025-10-12T19:55:00Z", st), "5m")
        self.assertIsNone(ev.classify_horizon("2025-10-12T20:00:00Z", st))
        self.assertIsNone(ev.classify_horizon("2025-10-12T20:05:00Z", st))

        self.assertTrue(ev.teams_match("KC", "Kansas City Chiefs", "NFL"))
        self.assertTrue(ev.teams_match("VGK", "Vegas Golden Knights", "NHL"))
        self.assertTrue(ev.teams_match("LAC", "Los Angeles Clippers", "NBA"))
        self.assertTrue(ev.teams_match("UTA", "Utah Mammoth", "NHL"))
        self.assertTrue(ev.teams_match("MTL", "Montréal Canadiens", "NHL"))
        self.assertFalse(ev.teams_match("KC", "Buffalo Bills", "NFL"))

    def test_settlement_push_and_slippage_payouts(self) -> None:
        self.assertEqual(ev.settle_bet(market="SPREAD", side="HOME", line=-3.0, home_win=1.0, actual_margin=3.0, actual_total=45.0), "PUSH")
        self.assertEqual(ev.settle_bet(market="SPREAD", side="HOME", line=-3.0, home_win=1.0, actual_margin=4.0, actual_total=45.0), "WON")
        self.assertEqual(ev.settle_bet(market="SPREAD", side="AWAY", line=-3.0, home_win=1.0, actual_margin=2.0, actual_total=45.0), "WON")
        self.assertEqual(ev.settle_bet(market="TOTAL", side="OVER", line=45.0, home_win=1.0, actual_margin=3.0, actual_total=45.0), "PUSH")
        self.assertEqual(ev.settle_bet(market="TOTAL", side="UNDER", line=45.5, home_win=1.0, actual_margin=3.0, actual_total=45.0), "WON")

        self.assertAlmostEqual(ev.payout_units("WON", 2.0, 0.0), 1.0, places=6)
        self.assertAlmostEqual(ev.payout_units("WON", 2.0, 0.01), (1.0 / 0.51) - 1.0, places=6)
        self.assertEqual(ev.payout_units("PUSH", 2.0, 0.01), 0.0)
        self.assertEqual(ev.payout_units("LOST", 2.0, 0.01), -1.0)

    def test_surface_clv_missing_is_none_never_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mf = _write_synthetic_release(Path(td))
            _, qdf, cdf = ev.verify_and_load_release(mf)
            surf = ev.build_best_sportsbook_surface(qdf, cdf)
            preds = pd.DataFrame(
                [
                    {
                        "agent": "antigravity", "model_version": "ag_v6_fundamental_v6.0", "cohort": "2025_WF",
                        "sport": "NFL", "game_id": "g1", "game_date": "2025-10-12", "home_team": "KC", "away_team": "BUF",
                        "home_win": 1.0, "actual_margin": 3.0, "actual_total": 45.0,
                        "p_home": 0.62, "pred_margin": 6.0, "sigma_margin": 13.5, "pred_total": 46.0, "sigma_total": 13.5,
                    },
                    {
                        "agent": "antigravity", "model_version": "ag_v6_fundamental_v6.0", "cohort": "2026_WF",
                        "sport": "NFL", "game_id": "g2", "game_date": "2026-10-11", "home_team": "KC", "away_team": "BUF",
                        "home_win": 0.0, "actual_margin": -4.0, "actual_total": 41.0,
                        "p_home": 0.60, "pred_margin": 3.0, "sigma_margin": 13.5, "pred_total": 46.0, "sigma_total": 13.5,
                    },
                ]
            )
            cells, mdf = ev.evaluate_predictions_on_surface(preds, surf, edge_min=0.02, n_boot=50)
            # evt_25_1 ML 60m has T-5m close (0.545 vs 0.525 -> +2.0c CLV)
            c25_ml_60 = [c for c in cells if c["eval_year"] == 2025 and c["market"] == "ML" and c["horizon"] == "60m"][0]
            self.assertEqual(c25_ml_60["clv_n"], 1)
            self.assertAlmostEqual(c25_ml_60["avg_clv_cents"], 2.0, places=3)
            # evt_26_1 ML 60m has NO T-5m snapshot -> CLV must be None (never 0.0!)
            c26_ml_60 = [c for c in cells if c["eval_year"] == 2026 and c["market"] == "ML" and c["horizon"] == "60m"][0]
            self.assertEqual(c26_ml_60["clv_n"], 0)
            self.assertIsNone(c26_ml_60["avg_clv_cents"])
            # evt_25_1 SPREAD -3.0 with actual_margin=3.0 settles as PUSH (0u P&L)
            c25_sp = [c for c in cells if c["eval_year"] == 2025 and c["market"] == "SPREAD"][0]
            self.assertEqual(c25_sp["pushes"], 1)
            self.assertEqual(c25_sp["units_pnl"], 0.0)

    def test_claude_and_codex_loaders_and_independence_and_registry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Synthetic Claude stage1 pickle with protected 2026-12-22 row that must be excluded
            cdir = root / "claude"
            cdir.mkdir()
            obj = {
                "model": {
                    "ids": ["g1", "g2", "g_prot"],
                    "dates": ["2025-10-12", "2026-10-11", "2026-12-22"],
                    "p_exp": np.array([0.60, 0.55, 0.70]),
                    "p_fixed": np.array([0.58, 0.54, 0.69]),
                    "m_exp": np.array([3.5, 1.5, 5.0]),
                    "t_exp": np.array([45.0, 44.0, 48.0]),
                    "meta": [
                        {"home": "KC", "away": "BUF", "hs": 24, "as": 21, "start_utc": "2025-10-12T20:00:00Z"},
                        {"home": "KC", "away": "BUF", "hs": 17, "as": 20, "start_utc": "2026-10-11T20:00:00Z"},
                        {"home": "KC", "away": "BUF", "hs": 30, "as": 10, "start_utc": "2026-12-22T01:15:00Z"},
                    ],
                }
            }
            (cdir / "nfl_stage1.pkl").write_bytes(pickle.dumps(obj))
            cdf, cmiss = ev.load_claude_rebuild_exports(cdir)
            self.assertFalse((cdf["game_id"] == "g_prot").any())
            self.assertIn("2026_FIXED_END2025", set(cdf["cohort"]))
            self.assertTrue(any("NBA" in m for m in cmiss))

            # Synthetic Codex v1 Parquet with cutoff guard
            xdir = root / "codex" / "NFL"
            (xdir / "v1").mkdir(parents=True)
            pd.DataFrame([{"game_id": "g1", "hn": "KC", "an": "BUF", "home_score": 24, "away_score": 21}]).to_parquet(
                xdir / "history.parquet", index=False
            )
            pd.DataFrame(
                [
                    {
                        "game_id": "g1", "day": "2025-10-12", "lead": 0, "method": "expanding", "cutoff": "2025-10-10",
                        "rotation": 0.57, "rotationM": 2.5, "rotationMsd": 13.0, "rotationT": 46.0, "rotationTsd": 13.5,
                    },
                    {
                        "game_id": "g1", "day": "2025-10-12", "lead": 0, "method": "expanding", "cutoff": "2025-10-12",  # invalid cutoff == day
                        "rotation": 0.99, "rotationM": 20.0, "rotationMsd": 13.0, "rotationT": 46.0, "rotationTsd": 13.5,
                    },
                ]
            ).to_parquet(xdir / "v1" / "predictions.parquet", index=False)
            xdf, xmiss = ev.load_codex_rebuild_exports(root / "codex")
            self.assertEqual(len(xdf), 1)
            self.assertAlmostEqual(float(xdf["p_home"].iloc[0]), 0.57, places=5)

            # Three-agent independence & held-out incremental LL on 80 synthetic common rows
            rng = np.random.default_rng(7)
            rows = []
            for i in range(80):
                dt = f"2025-10-{(i % 28) + 1:02d}"
                mk = float(np.clip(0.5 + 0.15 * rng.normal(), 0.15, 0.85))
                y = float(rng.random() < mk)
                for ag, noise in (("antigravity", 0.04), ("claude", 0.05), ("codex", 0.03)):
                    p = float(np.clip(mk + noise * rng.normal(), 0.05, 0.95))
                    rows.append(
                        {
                            "agent": ag, "sport": "NFL", "event_id": f"e{i}", "market": "ML",
                            "line": None, "horizon": "60m", "game_date": dt, "prob_a": p,
                            "novig_a": mk, "y_a": y, "qualified": abs(p - mk) > 0.03,
                            "pick_side": "HOME" if p > mk else "AWAY",
                        }
                    )
            indep = ev.compute_three_agent_independence(pd.DataFrame(rows))
            self.assertIn("antigravity_vs_claude", indep["pairs"])
            self.assertIn("antigravity_vs_codex", indep["pairs"])
            self.assertIn("claude_vs_codex", indep["pairs"])
            self.assertIn("market_only_test_ll", indep["heldout_incremental_ll"])

            # Idempotent registry append preserves failures and never duplicates
            reg = root / "EXPERIMENT_REGISTRY.jsonl"
            sample_cell = {
                "agent": "antigravity", "model_version": "ag_v6_fundamental_v6.0", "cohort": "2025_WF",
                "sport": "NFL", "eval_year": 2025, "market": "ML", "horizon": "60m",
                "n_priced_lines": 100, "n_plays": 40, "wins": 18, "losses": 22, "pushes": 0,
                "units_pnl": -5.2, "usd100_pnl": -520.0, "roi_pct": -13.0, "roi_ci95_lo_pct": -25.0,
                "roi_ci95_hi_pct": -1.0, "roi_slip1_pct": -15.0, "roi_slip2_pct": -17.0,
                "max_drawdown_usd100": 800.0, "avg_clv_cents": -0.5, "clv_n": 35,
                "brier": 0.22, "log_loss": 0.64, "market_log_loss": 0.61,
                "delta_log_loss_vs_market": 0.03, "strategy_verdict": "FAILS_COSTS",
            }
            n1 = ev.append_experiment_registry(
                reg, [sample_cell], release_id="rel1", report_rel_path="r.md", evaluated_utc="2026-12-24T23:30:00Z", edge_min=0.02
            )
            n2 = ev.append_experiment_registry(
                reg, [sample_cell], release_id="rel1", report_rel_path="r.md", evaluated_utc="2026-12-24T23:30:00Z", edge_min=0.02
            )
            self.assertEqual(n1, 1)
            self.assertEqual(n2, 0)

    def test_streaming_publish_and_sport_filtered_verify(self) -> None:
        import odds_2526_publish_release as pub

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wh = root / "wh"
            cdir = wh / "raw_cache" / "historical_odds" / "americanfootball_nfl"
            cdir.mkdir(parents=True)
            env = {
                "sport": "NFL",
                "requested_time_utc": "2025-10-12T19:00:00Z",
                "observation_time_utc": "2026-12-24T20:00:00Z",
                "payload": {
                    "timestamp": "2025-10-12T18:58:00Z",
                    "data": [
                        {
                            "id": "evt_pub_1",
                            "sport_key": "americanfootball_nfl",
                            "commence_time": "2025-10-12T20:00:00Z",
                            "home_team": "Kansas City Chiefs",
                            "away_team": "Buffalo Bills",
                            "bookmakers": [
                                {
                                    "key": "pinnacle",
                                    "title": "Pinnacle",
                                    "last_update": "2025-10-12T18:55:00Z",
                                    "markets": [
                                        {
                                            "key": "h2h",
                                            "last_update": "2025-10-12T18:55:00Z",
                                            "outcomes": [
                                                {"name": "Kansas City Chiefs", "price": -115},
                                                {"name": "Buffalo Bills", "price": 105},
                                            ],
                                        }
                                    ],
                                }
                            ],
                        },
                        {
                            "id": "evt_protected_20261222",
                            "sport_key": "americanfootball_nfl",
                            "commence_time": "2026-12-22T01:15:00Z",
                            "home_team": "Kansas City Chiefs",
                            "away_team": "New England Patriots",
                            "bookmakers": [
                                {
                                    "key": "pinnacle",
                                    "title": "Pinnacle",
                                    "last_update": "2025-10-12T18:55:00Z",
                                    "markets": [
                                        {
                                            "key": "h2h",
                                            "last_update": "2025-10-12T18:55:00Z",
                                            "outcomes": [
                                                {"name": "Kansas City Chiefs", "price": -150},
                                                {"name": "New England Patriots", "price": 130},
                                            ],
                                        }
                                    ],
                                }
                            ],
                        },
                    ],
                },
            }
            (cdir / "snap1.json").write_text(json.dumps(env), encoding="utf-8")
            rel_base = root / "releases"
            man = pub.publish_immutable_release(wh, rel_base, release_id="rel_stream_test", batch_rows=10)
            self.assertEqual(man["excluded_protected_rows"], 1)
            self.assertEqual(man["artifacts"]["odds_v4_quotes_2025.parquet"]["rows"], 1)
            self.assertEqual(man["artifacts"]["odds_v4_quotes_2026.parquet"]["rows"], 0)
            mf_out, q_sp, c_sp = ev.verify_and_load_release(rel_base / "ACTIVE_RELEASE.json", sport_filter="NFL")
            self.assertEqual(mf_out["release_id"], "rel_stream_test")
            self.assertEqual(len(q_sp), 1)
            self.assertEqual(len(c_sp), 1)
            # Cleanup 0555 dir permission before TemporaryDirectory teardown
            os.chmod(rel_base / "rel_stream_test", 0o755)

    def test_refuses_live_trading_env(self) -> None:
        old = os.environ.get("POLYMARKET_LIVE_TRADING")
        try:
            os.environ["POLYMARKET_LIVE_TRADING"] = "1"
            with self.assertRaises(RuntimeError):
                ev.main()
        finally:
            if old is None:
                os.environ.pop("POLYMARKET_LIVE_TRADING", None)
            else:
                os.environ["POLYMARKET_LIVE_TRADING"] = old


if __name__ == "__main__":
    unittest.main()
