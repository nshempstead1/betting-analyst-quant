"""Regression tests for the rebuilt single-model-per-sport dashboard."""
from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone

from betting_analyst.dashboard import DASHBOARD_HTML, PWA_SERVICE_WORKER_JS
from betting_analyst.winning_games_board import (
    ACTIVE_WINNING_MODEL_BY_SPORT,
    build_winning_games_board,
)


class TestSingleModelDashboard(unittest.TestCase):
    def test_one_active_model_per_sport_and_zero_legacy_tabs(self) -> None:
        self.assertEqual(
            ACTIVE_WINNING_MODEL_BY_SPORT,
            {
                "NCAAB": "ncaab_6yr",
                "NBA": "nba_6yr",
                "NHL": "nhl_6yr",
                "NFL": "nfl_6yr",
                "NCAAF": "ncaaf_6yr",
            },
        )
        for mv in ("nba_6yr", "nhl_6yr", "ncaab_6yr", "nfl_6yr", "ncaaf_6yr"):
            self.assertIn(mv, DASHBOARD_HTML)
        for old_mv in ("ncaab_v10", "nba_v12", "nhl_v11", "nfl_v7", "ncaaf_v7"):
            self.assertNotIn(old_mv, DASHBOARD_HTML, f"Old model version still present: {old_mv}")
        for agent_label in ("Antigravity", "Claude", "Codex", "Combined"):
            self.assertIn(agent_label, DASHBOARD_HTML, f"Phase 8 agent view missing: {agent_label}")
        for legacy in ("Market Maker", "Model Arena", "Pinnacle Edge"):
            self.assertNotIn(legacy, DASHBOARD_HTML, f"Legacy UI text still present: {legacy}")
        for tab_id in ("nt-plays", "nt-games", "nt-records", "nt-account"):
            self.assertIn(tab_id, DASHBOARD_HTML)
        self.assertIn("edge-pwa-v35", PWA_SERVICE_WORKER_JS)

    @unittest.skipUnless(shutil.which("node"), "Node.js required for JS syntax check")
    def test_inline_javascript_parses_cleanly_and_grades_current_status(self) -> None:
        scripts = re.findall(r"<script>([\s\S]*?)</script>", DASHBOARD_HTML)
        self.assertEqual(len(scripts), 1)
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
            tf.write(scripts[0])
            js_path = tf.name
        try:
            proc = subprocess.run(["node", "--check", js_path], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            # Execute playStatus / getActivePlays / summarizePlays + Maker/Taker & Max bet-slip sizing
            harness = (
                "const vm = require('vm');\n"
                "const fs = require('fs');\n"
                "const code = fs.readFileSync(process.argv[1], 'utf8').replace(/\\/\\* ---------- BOOT ---------- \\*\\/[\\s\\S]*$/, '');\n"
                "const ctx = { window: {}, document: {}, navigator: {}, setInterval: () => 0, Date, Number, String, Set, Object, Array, Math, Intl, console };\n"
                "vm.createContext(ctx);\n"
                "vm.runInContext(code, ctx);\n"
                "const out = vm.runInContext(`(() => {\n"
                "  const in1h = new Date(Date.now() + 1 * 3600000).toISOString();\n"
                "  const in3h = new Date(Date.now() + 3 * 3600000).toISOString();\n"
                "  const in12h = new Date(Date.now() + 12 * 3600000).toISOString();\n"
                "  const past = new Date(Date.now() - 86400000).toISOString();\n"
                "  state.paper = { plays: [\n"
                "    { model_version: 'nba_6yr', sport: 'NBA', current_status: 'WON', units_pnl: 0.8961, clv_cents: 1.5, scheduled_start_utc: past },\n"
                "    { model_version: 'nba_6yr', sport: 'NBA', current_status: 'LOST', units_pnl: -1.0, clv_cents: 2.05, scheduled_start_utc: past },\n"
                "    { model_version: 'nba_6yr', sport: 'NBA', current_status: 'LOST', was_withdrawn: true, units_pnl: -1.0, scheduled_start_utc: past },\n"
                "    { model_version: 'nba_v12', sport: 'NBA', current_status: 'LOST', units_pnl: -1.0, scheduled_start_utc: past },\n"
                "    { model_version: 'ncaab_6yr', sport: 'NCAAB', current_status: 'OPEN', units_pnl: 0.0, scheduled_start_utc: in3h },\n"
                "    { model_version: 'nba_6yr', sport: 'NBA', current_status: 'OPEN', units_pnl: 0.0, scheduled_start_utc: in1h },\n"
                "    { model_version: 'ncaab_6yr', sport: 'NCAAB', current_status: 'OPEN', units_pnl: 0.0, scheduled_start_utc: in12h },\n"
                "    { model_version: 'nhl_6yr', sport: 'NHL', current_status: 'OPEN', units_pnl: 0.0, scheduled_start_utc: in3h },\n"
                "    { model_version: 'nfl_6yr', sport: 'NFL', current_status: 'OPEN', units_pnl: 0.0, scheduled_start_utc: in3h },\n"
                "  ] };\n"
                "  state.overview = { account: { buying_power: 304.65 } };\n"
                "  state.slipBook = { tick: 0.005, min_qty: 1 };\n"
                "  const up = getActivePlays(true);\n"
                "  const all = getActivePlays(false);\n"
                "  const sum = summarizePlays(all);\n"
                "  const maxTaker = resolveSlipQty('max', 0.52, false);\n"
                "  const maxMaker = resolveSlipQty('MAX', 0.52, true);\n"
                "  const costTaker = calcTotalOrderCost(maxTaker, 0.52, false);\n"
                "  const costTakerPlus1 = calcTotalOrderCost(maxTaker + 1, 0.52, false);\n"
                "  const costMaker = calcTotalOrderCost(maxMaker, 0.52, true);\n"
                "  const costMakerPlus1 = calcTotalOrderCost(maxMaker + 1, 0.52, true);\n"
                "  const snapHalf = snapToTickCents(51.3, 0.005);\n"
                "  const snapCent = snapToTickCents(51.3, 0.01);\n"
                "  return JSON.stringify({\n"
                "    upLen: up.length, allLen: all.length, w: sum.w, l: sum.l, open: sum.open, pnl: Number(sum.unitsPnl.toFixed(4)),\n"
                "    maxTaker, maxMaker, costTaker, costTakerPlus1, costMaker, costMakerPlus1, snapHalf, snapCent\n"
                "  });\n"
                "})()`, ctx);\n"
                "console.log(out);\n"
            )
            run = subprocess.run(["node", "-e", harness, js_path], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            res = json.loads(run.stdout.strip())
            # Phase 8: Records grades EVERY qualifying play (including withdrawn & prior versions) -> 9 total, 1W-3L, -2.1039u
            self.assertEqual(
                {k: res[k] for k in ("upLen", "allLen", "w", "l", "open", "pnl")},
                {"upLen": 3, "allLen": 9, "w": 1, "l": 3, "open": 5, "pnl": -2.1039},
            )
            # Maker ($0 fee) strictly gets more contracts than Taker (0.0695 gross fee), and neither exceeds $304.65 buying power
            self.assertGreater(res["maxMaker"], res["maxTaker"])
            self.assertLessEqual(res["costTaker"], 304.65)
            self.assertGreater(res["costTakerPlus1"], 304.65)
            self.assertLessEqual(res["costMaker"], 304.65)
            self.assertGreater(res["costMakerPlus1"], 304.65)
            self.assertEqual(res["snapHalf"], 51.5)
            self.assertEqual(res["snapCent"], 51)
        finally:
            pathlib.Path(js_path).unlink(missing_ok=True)

    def test_winning_games_board_strips_legacy_keys_and_computes_nba_nhl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            comp_path = td / "latest.json"
            cache_dir = td / "cache"
            cache_dir.mkdir()

            comp_path.write_text(
                json.dumps(
                    {
                        "generated": "2026-12-28T21:00:00Z",
                        "errors": [["NBA", "codex", "LegacyErr"]],
                        "games": [
                            {
                                "sport": "NBA",
                                "slug": "nba-no-tor-2026-12-28",
                                "start": "2026-12-29T00:30:00Z",
                                "date": "2026-12-28",
                                "away": "NO Pelicans",
                                "home": "TOR Raptors",
                                "teams": ["NOP", "TOR"],
                                "checked": "2026-12-28T21:00:00Z",
                                "versions": {"codex": "old_codex", "original": "old_nba", "claude": "old_claude"},
                                "markets": [
                                    {
                                        "market_type": "ML",
                                        "slug": "aec-nba-no-tor-2026-12-28",
                                        "line": None,
                                        "bid": 0.37,
                                        "ask": 0.38,
                                        "main": "posted",
                                        "probabilities": {"codex": 0.5, "original": 0.5, "claude": 0.5},
                                    },
                                    {
                                        "market_type": "TOTAL",
                                        "slug": "atc-nba-no-tor-224pt5",
                                        "line": 224.5,
                                        "bid": 0.49,
                                        "ask": 0.51,
                                        "main": "posted",
                                        "probabilities": {"codex": 0.5, "original": 0.5, "claude": 0.5},
                                    },
                                ],
                            },
                            {
                                "sport": "NHL",
                                "slug": "nhl-nas-fla-2026-12-28",
                                "start": "2026-12-29T00:00:00Z",
                                "date": "2026-12-28",
                                "away": "NSH Predators",
                                "home": "FLA Panthers",
                                "teams": ["NSH", "FLA"],
                                "checked": "2026-12-28T21:00:00Z",
                                "markets": [
                                    {
                                        "market_type": "ML",
                                        "slug": "aec-nhl-nas-fla-2026-12-28",
                                        "line": None,
                                        "bid": 0.38,
                                        "ask": 0.39,
                                        "main": "posted",
                                        "probabilities": {"codex": 0.504, "original": 0.506, "claude": 0.457},
                                    },
                                    {
                                        "market_type": "SPREAD",
                                        "slug": "asc-nhl-nas-fla-2026-12-28-pos-1pt5",
                                        "line": 1.5,
                                        "bid": 0.60,
                                        "ask": 0.62,
                                        "main": "posted",
                                        "probabilities": {"codex": 0.68, "original": 0.68, "claude": 0.67},
                                    },
                                ],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (cache_dir / "nba_v8_predictions.json").write_text(
                json.dumps(
                    {
                        "model_version": "nba_v12",
                        "generated_utc": "2026-12-28T21:30:00Z",
                        "games": [
                            {
                                "home_team": "Toronto Raptors",
                                "away_team": "New Orleans Pelicans",
                                "scheduled_start_utc": "2026-12-29T00:30:00Z",
                                "v8_margin": 0.18,
                                "v8_ml_prob": 0.495,
                                "v8_sigma_m": 12.89,
                                "v12_reg_total": 217.7,
                                "v12_exp_total": 219.2,
                                "v12_p_ot": 0.057,
                                "v12_ot_add": 25.3,
                                "v12_sig_reg": 17.55,
                                "v12_sig_ot": 21.26,
                                "injury_adj_margin_delta": -2.6,
                                "home_injuries_applied": [{"player": "Scottie Barnes", "status": "Out", "impact_pts": 4.4}],
                                "away_injuries_applied": [],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (cache_dir / "nhl_v8_predictions.json").write_text(
                json.dumps(
                    {
                        "model_version": "nhl_v11",
                        "generated_utc": "2026-12-28T21:30:00Z",
                        "games": [
                            {
                                "home_code": "FLA",
                                "away_code": "NSH",
                                "scheduled_start_utc": "2026-12-29T00:00:00Z",
                                "v8_ml_prob": 0.601,
                                "v8_margin": 0.54,
                                "v8_sigma_m": 2.47,
                                "home_goalie_name": "Akira Schmid",
                                "home_goalie_status": "Confirmed",
                                "away_goalie_name": "Juuse Saros",
                                "away_goalie_status": "Expected",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            out = build_winning_games_board(
                comparison_path=comp_path,
                cache_dir=cache_dir,
                now_dt=datetime(2026, 12, 28, 21, 30, 0, tzinfo=timezone.utc),
            )
            self.assertEqual(out["errors"], [])
            self.assertEqual(len(out["games"]), 2)
            nba_g, nhl_g = out["games"]
            self.assertEqual(nba_g["model_version"], "nba_6yr")
            self.assertIn("Scottie Barnes", nba_g["context"])
            self.assertIn("Proj total 219.2", nba_g["context"])
            nba_ml_probs = nba_g["markets"][0]["probabilities"]
            nba_tot_probs = nba_g["markets"][1]["probabilities"]
            self.assertIn("winning", nba_ml_probs)
            self.assertIn("winning", nba_tot_probs)
            self.assertLess(nba_tot_probs["winning"], 0.48)
            for k in ("codex", "original", "claude"):
                self.assertNotIn(k, nba_ml_probs)
                self.assertNotIn(k, nba_tot_probs)

            # NHL is consistently ML-only across all timeframes
            self.assertEqual(nhl_g["model_version"], "nhl_6yr")
            self.assertIn("ML only", nhl_g["context"])
            self.assertIn("winning", nhl_g["markets"][0]["probabilities"])
            self.assertEqual(nhl_g["markets"][1]["probabilities"], {})

    def test_5_venue_line_shopping_comparator_and_ui_badges(self) -> None:
        from betting_analyst.venue_shopping import (
            enrich_paper_plays_with_venues,
            evaluate_5_venues_for_side,
        )

        # Sample Odds API event matching New Orleans Pelicans @ Detroit Pistons (-9.5 main line, BetMGM at -8.5)
        ev = {
            "away_team": "New Orleans Pelicans",
            "home_team": "Detroit Pistons",
            "commence_time": "2026-12-31T00:10:00Z",
            "bookmakers": [
                {
                    "key": "kalshi",
                    "last_update": "2026-12-30T15:44:16Z",
                    "markets": [
                        {
                            "key": "spreads",
                            "outcomes": [
                                {"name": "Detroit Pistons", "point": -9.5, "price": 2.04},  # 49c ask + 1.75c fee = 50.75% BE
                                {"name": "New Orleans Pelicans", "point": 9.5, "price": 1.92},
                            ],
                        }
                    ],
                },
                {
                    "key": "draftkings",
                    "last_update": "2026-12-30T15:44:20Z",
                    "markets": [
                        {
                            "key": "spreads",
                            "outcomes": [
                                {"name": "Detroit Pistons", "point": -9.5, "price": 1.97},  # 50.76% BE
                                {"name": "New Orleans Pelicans", "point": 9.5, "price": 1.85},
                            ],
                        }
                    ],
                },
                {
                    "key": "fanduel",
                    "last_update": "2026-12-30T15:44:10Z",
                    "markets": [
                        {
                            "key": "spreads",
                            "outcomes": [
                                {"name": "Detroit Pistons", "point": -9.5, "price": 1.91},  # 52.36% BE
                                {"name": "New Orleans Pelicans", "point": 9.5, "price": 1.91},
                            ],
                        }
                    ],
                },
                {
                    "key": "betmgm",
                    "last_update": "2026-12-30T15:43:20Z",
                    "markets": [
                        {
                            "key": "spreads",
                            "outcomes": [
                                {"name": "Detroit Pistons", "point": -8.5, "price": 1.91},  # 1 full pt better (-8.5 vs -9.5)!
                                {"name": "New Orleans Pelicans", "point": 8.5, "price": 1.91},
                            ],
                        }
                    ],
                },
            ],
        }

        # Home side (NO) Detroit -9.5 (Polymarket away line = +9.5) at model_prob=0.56, Polymarket ask=0.51 (52.74% BE)
        comp = evaluate_5_venues_for_side(
            sport="NBA",
            market_type="SPREAD",
            side="NO",
            line=9.5,
            model_prob=0.56,
            pm_ask=0.51,
            matched_event=ev,
            pm_updated_utc="2026-12-30T15:44:00Z",
        )
        self.assertIsNotNone(comp)
        assert comp is not None
        self.assertEqual(len(comp["venues"]), 5)
        # BetMGM at -8.5 (-110) gives +1.0 full point better spread (~+3.1% cover prob boost -> ~59.1% vs 52.36% BE = +6.7%)
        best = comp["best_venue"]
        self.assertEqual(best["venue"], "betmgm")
        self.assertTrue(best["differs_line"])
        self.assertIn("-8.5", best["price_display"])
        self.assertGreater(best["edge_gain_vs_pm"], 0.03)
        # Second best should be Kalshi (49c + 1.75c = 50.75% BE -> +5.25% edge) ahead of DraftKings (1/1.97 = 50.76% BE -> +5.24%)
        self.assertEqual(comp["venues"][1]["venue"], "kalshi")
        self.assertEqual(comp["venues"][1]["price_display"], "49¢")
        self.assertEqual(comp["venues"][2]["venue"], "draftkings")

        # Verify enrich_paper_plays_with_venues attaches best_venue onto OPEN plays and skips settled plays
        with tempfile.TemporaryDirectory() as tmp:
            cdir = pathlib.Path(tmp)
            (cdir / "venue_odds_nba.json").write_text(
                json.dumps(
                    {
                        "sport": "NBA",
                        "fetched_utc": "2026-12-30T15:45:00Z",
                        "events": [ev],
                    }
                ),
                encoding="utf-8",
            )
            plays = [
                {
                    "sport": "NBA",
                    "model_version": "nba_6yr",
                    "current_status": "OPEN",
                    "matchup": "NOP @ DET",
                    "market": "SPREAD",
                    "market_slug": "asc-nba-nop-det-pos-9pt5",
                    "side": "NO",
                    "line": 9.5,
                    "probability": 0.56,
                    "best_ask": 0.51,
                    "edge": 0.0326,
                    "scheduled_start_utc": "2026-12-31T00:10:00Z",
                },
                {
                    "sport": "NBA",
                    "model_version": "nba_6yr",
                    "current_status": "WON",
                    "matchup": "BOS @ NYK",
                    "market": "ML",
                    "market_slug": "aec-nba-bos-nyk",
                    "side": "NO",
                    "line": None,
                    "probability": 0.62,
                    "best_ask": 0.55,
                    "edge": 0.0528,
                    "scheduled_start_utc": "2026-12-29T00:10:00Z",
                },
            ]
            enriched = enrich_paper_plays_with_venues(
                plays,
                cache_dir=cdir,
                allow_live_fetch_on_miss=False,
                now_dt=datetime(2026, 12, 30, 15, 50, 0, tzinfo=timezone.utc),
            )
            self.assertIn("best_venue", enriched[0])
            self.assertEqual(enriched[0]["best_venue"]["venue"], "betmgm")
            self.assertEqual(len(enriched[0]["venue_quotes"]), 5)
            self.assertNotIn("best_venue", enriched[1])

    def test_stale_bookmaker_lines_are_rejected_for_live_display(self) -> None:
        from betting_analyst.venue_shopping import evaluate_5_venues_for_side

        now = datetime(2026, 12, 30, 19, 15, 0, tzinfo=timezone.utc)
        ev = {
            "away_team": "Boston Celtics",
            "home_team": "Chicago Bulls",
            "bookmakers": [
                {
                    "key": "draftkings",
                    "last_update": "2026-12-30T19:12:00Z",  # 3 min old (LIVE)
                    "markets": [{"key": "spreads", "outcomes": [
                        {"name": "Chicago Bulls", "point": 12.5, "price": 1.95},
                        {"name": "Boston Celtics", "point": -12.5, "price": 1.87},
                    ]}],
                },
                {
                    "key": "fanduel",
                    "last_update": "2026-12-30T18:30:00Z",  # 45 min old (STALE -> must be excluded!)
                    "markets": [{"key": "spreads", "outcomes": [
                        {"name": "Chicago Bulls", "point": 13.5, "price": 2.00},
                        {"name": "Boston Celtics", "point": -13.5, "price": 1.83},
                    ]}],
                },
            ],
        }
        res = evaluate_5_venues_for_side(
            sport="NBA",
            market_type="SPREAD",
            side="NO",
            line=-12.5,
            model_prob=0.57,
            pm_ask=0.52,
            matched_event=ev,
            pm_updated_utc="2026-12-30T19:14:30Z",
            now_dt=now,
            max_book_age_seconds=1200,
        )
        self.assertIsNotNone(res)
        venues = [v["venue"] for v in res["venues"]]
        self.assertIn("draftkings", venues)
        self.assertIn("polymarket", venues)
        self.assertNotIn("fanduel", venues)
        self.assertEqual(res["best_venue"]["venue"], "draftkings")

    def test_nfl_6yr_spread_collector_and_winning_games_board(self) -> None:
        from betting_analyst.paper_tracking import (
            _collect_antigravity_nfl_6yr,
            _nfl_empirical_home_cover_prob,
        )

        # 1. Empirical key-number cover prob: home projected +7.5 vs home -10.5 (away +10.5)
        hist = {"-10": 10, "-3": 20, "3": 30, "7": 25, "14": 15}
        p_emp = _nfl_empirical_home_cover_prob(7.5, -10.5, sig_m=12.88, margin_hist=hist, margin_mean=2.0)
        self.assertGreater(p_emp, 0.30)
        self.assertLess(p_emp, 0.55)

        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            cache_dir = td / "cache"
            cache_dir.mkdir()
            (td / "paper_tracking").mkdir()

            nfl_pred = {
                "model_version": "nfl_6yr",
                "generated_utc": "2026-12-31T20:00:00Z",
                "config": {
                    "data_cutoff_date": "2026-12-28",
                    "sig_m": 12.88,
                    "margin_mean": 2.0,
                    "margin_hist": {"-14": 10, "-7": 15, "-3": 20, "3": 25, "7": 20, "10": 10},
                },
                "games": [
                    {
                        "game_id": "2026_17_BAL_CIN",
                        "game_date": "2026-12-31",
                        "scheduled_start_utc": "2027-01-01T01:15:00Z",
                        "home_code": "CIN",
                        "away_code": "BAL",
                        "home_team": "Cincinnati Bengals",
                        "away_team": "Baltimore Ravens",
                        "home_qb_name": "Joe Burrow",
                        "away_qb_name": "Jacoby Brissett",
                        "is_dome": False,
                        "temp_f": 34.0,
                        "wind_mph": 2.0,
                        "qb_injury_alerts": [],
                        "p_margin": 4.0,
                        "sig_m": 12.88,
                    }
                ],
            }
            (cache_dir / "nfl_6yr_predictions.json").write_text(json.dumps(nfl_pred), encoding="utf-8")

            # Live comparison board test: SPREAD gets model prob + context, ML & TOTAL stay blank
            comp_path = td / "latest.json"
            comp_path.write_text(
                json.dumps(
                    {
                        "generated": "2026-12-31T20:10:00Z",
                        "games": [
                            {
                                "sport": "NFL",
                                "slug": "nfl-bal-cin-2026-12-31",
                                "start": "2027-01-01T01:15:00Z",
                                "date": "2026-12-31",
                                "away": "BAL Ravens",
                                "home": "CIN Bengals",
                                "teams": ["BAL", "CIN"],
                                "checked": "2026-12-31T20:10:00Z",
                                "markets": [
                                    {"market_type": "ML", "slug": "aec-nfl-bal-cin", "line": None, "bid": 0.16, "ask": 0.17, "main": "posted"},
                                    {"market_type": "SPREAD", "slug": "asc-nfl-bal-cin-pos-10pt5", "line": 10.5, "bid": 0.48, "ask": 0.50, "main": "inferred"},
                                    {"market_type": "TOTAL", "slug": "atc-nfl-bal-cin-51pt5", "line": 51.5, "bid": 0.49, "ask": 0.51, "main": "inferred"},
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            board = build_winning_games_board(
                comparison_path=comp_path,
                cache_dir=cache_dir,
                now_dt=datetime(2026, 12, 31, 20, 15, 0, tzinfo=timezone.utc),
            )
            self.assertEqual(len(board["games"]), 1)
            ng = board["games"][0]
            self.assertEqual(ng["model_version"], "nfl_6yr")
            self.assertIn("Brissett @ Burrow", ng["context"])
            self.assertIn("34°F 2mph", ng["context"])
            self.assertIn("Spread only", ng["context"])
            self.assertEqual(ng["markets"][0]["probabilities"], {})
            self.assertIn("winning", ng["markets"][1]["probabilities"])
            self.assertGreater(ng["markets"][1]["probabilities"]["winning"], 0.60)
            self.assertEqual(ng["markets"][2]["probabilities"], {})

            arena_items = [
                {
                    "sport": "NFL",
                    "event_slug": "nfl-bal-cin-2026-12-31",
                    "event_date": "2026-12-31",
                    "start_time": "2027-01-01T01:15:00Z",
                    "market_slug": "asc-nfl-bal-cin-pos-10pt5",
                    "market_type": "SPREAD",
                    "line": 10.5,
                    "matchup": "BAL Ravens @ CIN Bengals",
                    "side": "YES",
                    "price_paid": 0.50,
                    "maker_bid_price": 0.48,
                    "live_quote_utc": "2026-12-31T20:14:00Z",
                },
                {
                    "sport": "NFL",
                    "event_slug": "nfl-bal-cin-2026-12-31",
                    "event_date": "2026-12-31",
                    "start_time": "2027-01-01T01:15:00Z",
                    "market_slug": "aec-nfl-bal-cin",
                    "market_type": "ML",
                    "line": None,
                    "matchup": "BAL Ravens @ CIN Bengals",
                    "side": "YES",
                    "price_paid": 0.17,
                    "maker_bid_price": 0.16,
                    "live_quote_utc": "2026-12-31T20:14:00Z",
                },
            ]

            # 2a. Without confirming steam (0% move), confirming steam >= +0.5% blocks the play
            blocked_plays, blocked_fcs, blocked_meta = _collect_antigravity_nfl_6yr(
                prod_data_dir=td,
                arena_items=arena_items,
                gen_utc="2026-12-31T20:14:00Z",
                now_str="2026-12-31T20:15:00Z",
                existing_ids=set(),
                book_cache={},
                refresh_live_books=False,
            )
            self.assertEqual(len(blocked_fcs), 1)
            self.assertEqual(len(blocked_plays), 0)
            self.assertGreaterEqual(blocked_meta["nfl_6yr_steam_blocked"], 1)

            # 2b. Seed opening quote ledger 20h before kickoff showing market moved toward BAL +10.5 (YES) by +3% (open NO 0.54 -> live NO 0.51)
            (cache_dir / "opening_market_quotes.json").write_text(
                json.dumps(
                    {
                        "NFL|nfl-bal-cin-2026-12-31|SPREAD": {
                            "first_seen_utc": "2026-12-31T05:00:00Z",
                            "open_p_mkt_no": 0.54,
                            "open_line": 10.5,
                        }
                    }
                ),
                encoding="utf-8",
            )
            plays, fcs, meta = _collect_antigravity_nfl_6yr(
                prod_data_dir=td,
                arena_items=arena_items,
                gen_utc="2026-12-31T20:14:00Z",
                now_str="2026-12-31T20:15:00Z",
                existing_ids=set(),
                book_cache={},
                refresh_live_books=False,
            )
            self.assertEqual(meta["nfl_6yr_cache_status"], "ok")
            self.assertEqual(len(fcs), 1)
            self.assertEqual(len(plays), 1)
            self.assertEqual(plays[0]["model_version"], "nfl_6yr")
            self.assertEqual(plays[0]["market"], "SPREAD")
            self.assertEqual(plays[0]["side"], "YES")
            self.assertGreater(plays[0]["edge"], 0.03)

    def test_historical_6yr_backtest_view_filtering_and_summary(self) -> None:
        from betting_analyst.dashboard import load_historical_backtest_view

        with tempfile.TemporaryDirectory() as tmp:
            cdir = pathlib.Path(tmp)
            sample = {
                "generated_utc": "2026-12-31T15:28:00Z",
                "benchmark": "Real Pinnacle T-6h",
                "years": [2021, 2022, 2023, 2024, 2025, 2026],
                "summary": {"n": 3, "w": 2, "l": 1, "p": 0, "units": 0.91, "roi": 30.33, "win_pct": 66.7, "pval": 0.01, "pos_yrs": 2},
                "matrix": [],
                "plays": [
                    {"year": 2026, "date": "2026-12-20", "sport": "NFL", "model_version": "nfl_6yr", "market": "SPREAD", "matchup": "BAL @ CIN", "selection": "BAL +10.5", "model_prob": 0.56, "pin_implied": 0.51, "pin_odds": "-104", "edge": 0.05, "steam": 0.01, "result": "WON", "units_pnl": 0.96},
                    {"year": 2026, "date": "2026-12-18", "sport": "NBA", "model_version": "nba_6yr", "market": "ML", "matchup": "BOS @ CHI", "selection": "CHI ML", "model_prob": 0.45, "pin_implied": 0.40, "pin_odds": "+150", "edge": 0.05, "steam": 0.02, "result": "LOST", "units_pnl": -1.0},
                    {"year": 2024, "date": "2024-03-10", "sport": "NCAAB", "model_version": "ncaab_6yr", "market": "SPREAD", "matchup": "Duke @ UNC", "selection": "Duke -3.5", "model_prob": 0.58, "pin_implied": 0.51, "pin_odds": "-105", "edge": 0.07, "steam": 0.01, "result": "WON", "units_pnl": 0.95},
                ],
            }
            (cdir / "historical_6yr_backtest.json").write_text(json.dumps(sample), encoding="utf-8")

            all_v = load_historical_backtest_view(cdir)
            self.assertTrue(all_v["ok"])
            self.assertEqual(all_v["total_filtered"], 3)
            self.assertEqual(all_v["filtered_summary"]["w"], 2)
            self.assertEqual(all_v["filtered_summary"]["l"], 1)

            y26 = load_historical_backtest_view(cdir, year="2026", sport="NFL")
            self.assertEqual(y26["total_filtered"], 1)
            self.assertEqual(y26["plays"][0]["selection"], "BAL +10.5")

            q_v = load_historical_backtest_view(cdir, q="duke")
            self.assertEqual(q_v["total_filtered"], 1)
            self.assertEqual(q_v["plays"][0]["year"], 2024)


if __name__ == "__main__":
    unittest.main()

