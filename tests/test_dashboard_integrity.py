"""Regression test suite for DASHBOARD-INTEGRITY-01.

Verifies:
  1. Single-source declarative model registry v2 invariants (1-primary-per-agent-sport,
     legacy quarantine, future declarative slots, explicit UNAVAILABLE entries).
  2. Zero silent fallback to legacy /api/comparison probabilities in official_plays_engine.
  3. Strict 1-agent-1-vote consensus & earlier-OOS combiner weighting.
  4. Honest fee, Dec-31-expiring 70% promo rebate exclusion, slippage stress, and
     separation of unfilled resting bids from immediately executable bestAsk.
  5. Trading safety flags (automated_trading_enabled=False, manual_execution_only=True).
"""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from datetime import datetime, timezone

from betting_analyst.model_registry_v2 import (
    DEFAULT_REGISTRY_PATH,
    load_enriched_model_registry,
    load_raw_registry,
    validate_registry_invariants,
)
from betting_analyst.official_plays_engine import (
    build_official_plays_payload,
    combine_agent_votes,
    compute_contract_pricing,
    official_gross_api_fee,
)


class TestDashboardIntegrity01(unittest.TestCase):
    def test_registry_invariants_and_declarative_slots(self) -> None:
        reg = load_raw_registry(DEFAULT_REGISTRY_PATH)
        models = reg["models"]
        primaries = [m for m in models if m["model_role"] == "PRIMARY_ACTIVE"]
        self.assertEqual(len(primaries), 15, "Expected 3 agents x 5 sports = 15 PRIMARY_ACTIVE models")

        # Unique (agent, sport) among PRIMARY_ACTIVE
        keys = {(m["agent"], m["sport"]) for m in primaries}
        self.assertEqual(len(keys), 15)

        # Promoted PROSPECTIVE_EXPERIMENTAL challengers (Claude v3.2 + Antigravity V6 + Antigravity V7 Sharp Power)
        exp_models = [m for m in models if m["model_role"] == "PROSPECTIVE_EXPERIMENTAL"]
        self.assertEqual(len(exp_models), 14, "Expected 3 Claude v3.2 + 6 Antigravity V6 + 5 Antigravity V7 PROSPECTIVE_EXPERIMENTAL models")
        exp_versions = {(m["agent"], m["sport"], m["model_version"]) for m in exp_models}
        self.assertTrue(
            {
                ("claude", "NCAAB", "ncaab_roster_v3.2"),
                ("claude", "NCAAB", "ncaab_kenpom_v3.2"),
                ("claude", "NHL", "nhl_players_v3.2"),
                ("antigravity", "NCAAB", "ag_v6_fundamental_v6.0"),
                ("antigravity", "NCAAB", "ag_v6_enhanced_v6.0"),
                ("antigravity", "NHL", "ag_v6_fundamental_v6.0"),
                ("antigravity", "NBA", "ag_v6_fundamental_v6.0"),
                ("antigravity", "NFL", "ag_v6_fundamental_v6.0"),
                ("antigravity", "NCAAF", "ag_v6_fundamental_v6.0"),
                ("antigravity", "NFL", "ag_v7_sharp_power"),
                ("antigravity", "NBA", "ag_v7_sharp_power"),
                ("antigravity", "NHL", "ag_v7_sharp_power"),
                ("antigravity", "NCAAB", "ag_v7_sharp_power"),
                ("antigravity", "NCAAF", "ag_v7_sharp_power"),
            }.issubset(exp_versions)
        )
        # Codex U03 remains ready in RESEARCH_OFFLINE pending live runner submission
        offline_versions = {m["model_version"] for m in models if m["model_role"] == "RESEARCH_OFFLINE"}
        self.assertIn("codex_U03", offline_versions)

        # Explicit UNAVAILABLE model for broken Claude NHL v3.1
        unavail = [m for m in models if m["model_version"] == "nhl_players_v3.1"]
        self.assertEqual(len(unavail), 1)
        self.assertEqual(unavail[0]["model_role"], "UNAVAILABLE")
        self.assertTrue(bool(unavail[0].get("unavailable_reason")))

        # Duplicate PRIMARY_ACTIVE must fail validation
        bad = {
            "models": [
                {"agent": "codex", "sport": "NFL", "model_version": "a", "model_role": "PRIMARY_ACTIVE"},
                {"agent": "codex", "sport": "NFL", "model_version": "b", "model_role": "PRIMARY_ACTIVE"},
            ]
        }
        with self.assertRaises(ValueError):
            validate_registry_invariants(bad)

        # Legacy model cannot be PRIMARY_ACTIVE
        bad_legacy = {
            "models": [
                {
                    "agent": "antigravity",
                    "sport": "NBA",
                    "model_version": "nba_v8",
                    "model_role": "PRIMARY_ACTIVE",
                    "validation_status": "LEGACY_DEPRECATED",
                }
            ]
        }
        with self.assertRaises(ValueError):
            validate_registry_invariants(bad_legacy)

    def test_honest_pricing_excludes_promo_rebate_and_separates_resting_bid(self) -> None:
        # At p=0.50: 6.95 * 0.25 = 1.7375 cents -> ceil = 2.0 cents ($0.02)
        self.assertAlmostEqual(official_gross_api_fee(0.50), 0.02, places=6)

        pr = compute_contract_pricing(
            prob=0.60,
            executable_best_ask=0.50,
            resting_bid=0.48,
            slippage_cents=1.0,
            now_utc=datetime(2026, 12, 24, 19, 0, tzinfo=timezone.utc),
        )
        self.assertAlmostEqual(pr["executable_best_ask"], 0.50, places=4)
        self.assertAlmostEqual(pr["gross_api_fee"], 0.02, places=4)
        self.assertAlmostEqual(pr["all_in_executable_cost"], 0.52, places=4)
        self.assertAlmostEqual(pr["gross_theoretical_edge"], 0.10, places=5)
        self.assertAlmostEqual(pr["net_ev_after_gross_fees"], 0.08, places=5)

        # Slippage +1c ask -> 0.51 + 0.02 fee = 0.53 -> net EV = 0.07
        self.assertAlmostEqual(pr["slippage_adjusted_ev"], 0.07, places=5)
        self.assertLess(pr["slippage_adjusted_ev"], pr["net_ev_after_gross_fees"])

        # Resting bid explicitly tagged NOT executable
        self.assertEqual(pr["resting_bid_status"], "UNFILLED_NOT_EXECUTABLE")
        self.assertAlmostEqual(pr["resting_bid_price"], 0.48, places=4)
        self.assertAlmostEqual(pr["resting_bid_theoretical_edge"], 0.12, places=5)

        # Dec-31-expiring 70% API promo rebate NEVER included in primary EV
        promo = pr["promo_rebate_70pct_info"]
        self.assertFalse(promo["included_in_primary_ev"])
        self.assertTrue(promo["active_now"])
        self.assertEqual(promo["expires_utc"], "2026-12-31T23:59:59Z")
        self.assertGreater(promo["hypothetical_rebated_ev"], pr["net_ev_after_gross_fees"])

        # After Dec 31, 2026 promo must show active_now=False
        pr_jan = compute_contract_pricing(
            prob=0.60,
            executable_best_ask=0.50,
            resting_bid=0.48,
            now_utc=datetime(2027, 1, 2, 0, 0, tzinfo=timezone.utc),
        )
        self.assertFalse(pr_jan["promo_rebate_70pct_info"]["active_now"])

    def test_combine_agent_votes_one_agent_one_vote_and_corr_downweight(self) -> None:
        # Insufficient earlier OOS settled -> baseline equal log-odds
        c_base = combine_agent_votes(
            {"antigravity": 0.60, "claude": 0.70},
            oos_brier_by_agent={"antigravity": (0.20, 5), "claude": (0.20, 5)},
        )
        self.assertEqual(c_base["vote_count"], 2)
        self.assertEqual(c_base["primary_method"], "EQUAL_LOG_ODDS_BASELINE")
        self.assertAlmostEqual(c_base["disagreement_pp"], 10.0, places=2)

        # Sufficient earlier OOS settled + high correlation between AG & Codex -> downweights AG/Codex vs independent Claude
        c_corr = combine_agent_votes(
            {"antigravity": 0.60, "codex": 0.60, "claude": 0.75},
            oos_brier_by_agent={
                "antigravity": (0.21, 50),
                "codex": (0.21, 50),
                "claude": (0.21, 50),
            },
            residual_corr_matrix={("antigravity", "codex"): 0.90, ("antigravity", "claude"): 0.10, ("codex", "claude"): 0.10},
        )
        self.assertEqual(c_corr["vote_count"], 3)
        self.assertEqual(c_corr["primary_method"], "OOS_CORR_PERF_LOG_ODDS")
        # Independent Claude receives strictly higher weight than either correlated twin
        self.assertGreater(c_corr["weights_used"]["claude"], c_corr["weights_used"]["antigravity"])
        self.assertGreater(c_corr["weights_used"]["claude"], c_corr["weights_used"]["codex"])
        self.assertAlmostEqual(sum(c_corr["weights_used"].values()), 1.0, places=3)

    def test_zero_silent_legacy_fallback_and_trading_safety(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            paper_dir = tdir / "paper"
            paper_dir.mkdir()

            # Legacy /api/comparison contains fake 0.95 legacy probabilities for all 3 models,
            # while forecasts.jsonl contains ONLY Antigravity PRIMARY_ACTIVE (and legacy claude_v1/codex_v2!)
            cmp_latest = tdir / "comparison_latest.json"
            cmp_latest.write_text(
                json.dumps(
                    {
                        "games": [
                            {
                                "sport": "NFL",
                                "slug": "nfl-hou-phi-2026-12-25",
                                "away": "HOU Texans",
                                "home": "PHI Eagles",
                                "date": "2026-12-25",
                                "start": "2026-12-25T20:00:00Z",
                                "checked": "2026-12-24T18:55:00Z",
                                "markets": [
                                    {
                                        "market_type": "ML",
                                        "slug": "aec-nfl-hou-phi-2026-12-25",
                                        "line": None,
                                        "bid": 0.54,
                                        "ask": 0.56,
                                        "main": "posted",
                                        "probabilities": {"original": 0.95, "codex": 0.95, "claude": 0.95},
                                    }
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # Write ONLY Antigravity PRIMARY_ACTIVE + legacy claude_v1 (must be ignored!)
            fc_rows = [
                {
                    "provider": "antigravity",
                    "sport": "NFL",
                    "model_version": "ag_v4_1_enhanced_v4.1",
                    "game_id": "401873140",
                    "game_date": "2026-12-25",
                    "away_team": "HOU",
                    "home_team": "PHI",
                    "scheduled_start_utc": "2026-12-25T20:00:00Z",
                    "forecast_utc": "2026-12-24T15:00:00Z",
                    "p_home": 0.35,  # -> p_yes (HOU) = 0.65
                    "pred_margin": -4.0,
                    "pred_total": 44.0,
                },
                {
                    "provider": "claude",
                    "sport": "NFL",
                    "model_version": "claude_v1",  # LEGACY -> MUST BE IGNORED!
                    "game_id": "401873140",
                    "game_date": "2026-12-25",
                    "away_team": "HOU",
                    "home_team": "PHI",
                    "scheduled_start_utc": "2026-12-25T20:00:00Z",
                    "forecast_utc": "2026-12-24T15:00:00Z",
                    "p_home": 0.05,
                },
            ]
            (paper_dir / "forecasts.jsonl").write_text(
                "\n".join(json.dumps(r) for r in fc_rows) + "\n", encoding="utf-8"
            )
            (paper_dir / "issued_plays.jsonl").write_text("", encoding="utf-8")
            (paper_dir / "current_quotes_latest.json").write_text("{}", encoding="utf-8")

            payload = build_official_plays_payload(
                registry_path=DEFAULT_REGISTRY_PATH,
                paper_dir=paper_dir,
                comparison_latest_path=cmp_latest,
                comparison_history_path=tdir / "missing_hist.json",
                now_utc=datetime(2026, 12, 24, 19, 0, tzinfo=timezone.utc),
            )

            self.assertFalse(payload["automated_trading_enabled"])
            self.assertTrue(payload["manual_execution_only"])
            self.assertFalse(payload["legacy_fallback_allowed"])
            self.assertEqual(len(payload["plays"]), 1)

            row = payload["plays"][0]
            # Antigravity used its PRIMARY_ACTIVE p_yes = 0.65 (NOT legacy 0.95!)
            self.assertEqual(row["agents"]["antigravity"]["status"], "ACTIVE")
            self.assertAlmostEqual(row["agents"]["antigravity"]["prob_selection"], 0.65, places=4)
            # Claude and Codex MUST be explicitly UNAVAILABLE (ZERO silent fallback to claude_v1 or legacy 0.95!)
            self.assertEqual(row["agents"]["claude"]["status"], "UNAVAILABLE")
            self.assertIsNone(row["agents"]["claude"]["prob_selection"])
            self.assertEqual(row["agents"]["codex"]["status"], "UNAVAILABLE")
            self.assertIsNone(row["agents"]["codex"]["prob_selection"])
            self.assertEqual(row["consensus"]["vote_count"], 1)
            self.assertEqual(row["consensus"]["primary_method"], "SINGLE_AGENT_ONLY")

    def test_enriched_registry_loads_cleanly_without_server_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            reg = load_enriched_model_registry(
                registry_path=DEFAULT_REGISTRY_PATH,
                paper_dir=tdir,
                warehouse_manifest=tdir / "none1.json",
                discovery_manifest=tdir / "none2.json",
                kenpom_pit_dir=tdir / "none3",
                scoreboard={},
            )
            self.assertEqual(reg["summary"]["primary_active_count"], 15)
            self.assertEqual(reg["summary"]["prospective_experimental_count"], 14)
            self.assertEqual(reg["summary"]["unavailable_count"], 1)
            self.assertEqual(reg["summary"]["research_offline_count"], 3)

    def test_unique_consensus_deduplicates_agent_variants(self) -> None:
        try:
            from betting_analyst.paper_tracking import _compute_unique_consensus_record
        except ImportError:
            self.skipTest("_compute_unique_consensus_record not present in this checkout")

        # 3 Antigravity variants (1 PRIMARY + 2 SECONDARY/LEGACY) + 2 Codex variants (1 PRIMARY + 1 SECONDARY)
        # + 1 PROSPECTIVE_EXPERIMENTAL (ag_v6_fundamental_v6.0) on the exact same NFL ML market
        # MUST yield strictly ONE unique 2-agent consensus decision (experimental excluded!).
        rows = [
            {"provider": "antigravity", "sport": "NFL", "model_version": "ag_v4_1_enhanced_v4.1", "market_slug": "aec-nfl-test", "line": None, "side": "YES", "pregame_valid": True, "issue_utc": "2026-12-24T12:00:00Z", "displayed_price": 0.50, "current_status": "WON", "units_pnl": 1.0, "paper_stake": 10.0, "paper_pnl": 10.0, "flags": []},
            {"provider": "antigravity", "sport": "NFL", "model_version": "ag_v6_fundamental_v6.0", "market_slug": "aec-nfl-test", "line": None, "side": "NO", "pregame_valid": True, "issue_utc": "2026-12-24T12:00:30Z", "displayed_price": 0.50, "current_status": "LOST", "units_pnl": -1.0, "paper_stake": 10.0, "paper_pnl": -10.0, "flags": []},
            {"provider": "antigravity", "sport": "NFL", "model_version": "ag_v4_1_fundamental_v4.1", "market_slug": "aec-nfl-test", "line": None, "side": "YES", "pregame_valid": True, "issue_utc": "2026-12-24T12:01:00Z", "displayed_price": 0.50, "current_status": "WON", "units_pnl": 1.0, "paper_stake": 10.0, "paper_pnl": 10.0, "flags": []},
            {"provider": "antigravity", "sport": "NFL", "model_version": "nfl_v6", "market_slug": "aec-nfl-test", "line": None, "side": "YES", "pregame_valid": True, "issue_utc": "2026-12-24T12:02:00Z", "displayed_price": 0.50, "current_status": "WON", "units_pnl": 1.0, "paper_stake": 10.0, "paper_pnl": 10.0, "flags": []},
            {"provider": "codex", "sport": "NFL", "model_version": "codex_nfl_fundamental_U02_1", "market_slug": "aec-nfl-test", "line": None, "side": "YES", "pregame_valid": True, "issue_utc": "2026-12-24T12:05:00Z", "displayed_price": 0.52, "current_status": "WON", "units_pnl": 0.923, "paper_stake": 10.0, "paper_pnl": 9.23, "flags": []},
            {"provider": "codex", "sport": "NFL", "model_version": "codex_nfl_enhanced_U02_1", "market_slug": "aec-nfl-test", "line": None, "side": "YES", "pregame_valid": True, "issue_utc": "2026-12-24T12:06:00Z", "displayed_price": 0.52, "current_status": "WON", "units_pnl": 0.923, "paper_stake": 10.0, "paper_pnl": 9.23, "flags": []},
        ]
        res = _compute_unique_consensus_record(rows)
        self.assertEqual(res["consensus_2_agents_unique"]["issued_plays"], 1)
        self.assertEqual(res["consensus_all_2plus_unique"]["issued_plays"], 1)
        self.assertEqual(res["consensus_all_2plus_unique"]["wins"], 1)
        self.assertEqual(res["consensus_3_agents_unique"]["issued_plays"], 0)

    def test_prospective_experimental_tier_separation(self) -> None:
        from betting_analyst.paper_tracking import classify_qualification_tier

        self.assertEqual(classify_qualification_tier("claude", "ncaab_roster_v3.2"), "PROSPECTIVE_EXPERIMENTAL")
        self.assertEqual(classify_qualification_tier("claude", "ncaab_kenpom_v3.2"), "PROSPECTIVE_EXPERIMENTAL")
        self.assertEqual(classify_qualification_tier("claude", "nhl_players_v3.2"), "PROSPECTIVE_EXPERIMENTAL")
        self.assertEqual(classify_qualification_tier("antigravity", "ag_v6_fundamental_v6.0"), "PROSPECTIVE_EXPERIMENTAL")
        self.assertEqual(classify_qualification_tier("antigravity", "ag_v6_enhanced_v6.0"), "PROSPECTIVE_EXPERIMENTAL")
        self.assertEqual(classify_qualification_tier("codex", "codex_nba_U03_1"), "PROSPECTIVE_EXPERIMENTAL")
        self.assertEqual(classify_qualification_tier("antigravity", "ag_v4_1_enhanced_v4.1"), "QUALIFIED_OFFICIAL")
        self.assertEqual(classify_qualification_tier("claude", "ncaab_fundamental_v3.1"), "QUALIFIED_OFFICIAL")
        self.assertEqual(classify_qualification_tier("codex", "codex_nhl_U02_1"), "QUALIFIED_OFFICIAL")


if __name__ == "__main__":
    unittest.main()
