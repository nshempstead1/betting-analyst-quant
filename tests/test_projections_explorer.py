import json
import re
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from betting_analyst.dashboard import DASHBOARD_HTML, PWA_SERVICE_WORKER_JS
from betting_analyst.projections_explorer import (
    build_full_game_projections,
    build_nfl_player_prop_projections,
    price_custom_game_line,
    prob_to_american_odds,
)


class TestProjectionsExplorer(unittest.TestCase):
    def test_price_custom_game_line_spread_and_total(self) -> None:
        # Away favored by 7.0 (SF 28.5 vs LAC 21.5)
        sp_half = price_custom_game_line(
            sport="NFL",
            exp_away=28.5,
            exp_home=21.5,
            market_type="SPREAD",
            line=-7.5,
            margin_std=13.5,
        )
        self.assertEqual(sp_half["market_type"], "SPREAD")
        self.assertEqual(sp_half["push_prob"], 0.0)
        self.assertAlmostEqual(sp_half["away_cover_prob"] + sp_half["home_cover_prob"], 1.0, places=3)
        self.assertLess(sp_half["away_cover_prob"], 0.50)

        # Whole-number spread yields non-zero push probability
        sp_whole = price_custom_game_line(
            sport="NFL",
            exp_away=28.5,
            exp_home=21.5,
            market_type="SPREAD",
            line=-7.0,
            margin_std=13.5,
        )
        self.assertGreater(sp_whole["push_prob"], 0.01)
        self.assertAlmostEqual(sp_whole["away_cover_prob"], 0.50, places=2)

        # Monotonicity: moving away line from -10.5 -> -3.5 increases away cover prob
        sp_hard = price_custom_game_line(
            sport="NFL", exp_away=28.5, exp_home=21.5, market_type="SPREAD", line=-10.5
        )
        sp_easy = price_custom_game_line(
            sport="NFL", exp_away=28.5, exp_home=21.5, market_type="SPREAD", line=-3.5
        )
        self.assertGreater(sp_easy["away_cover_prob"], sp_hard["away_cover_prob"])

        # Total: projected 50.0 vs 47.5 (over > 50%) vs 53.5 (over < 50%)
        tot_low = price_custom_game_line(
            sport="NFL", exp_away=28.5, exp_home=21.5, market_type="TOTAL", line=47.5
        )
        tot_high = price_custom_game_line(
            sport="NFL", exp_away=28.5, exp_home=21.5, market_type="TOTAL", line=53.5
        )
        tot_whole = price_custom_game_line(
            sport="NFL", exp_away=28.5, exp_home=21.5, market_type="TOTAL", line=50.0
        )
        self.assertGreater(tot_low["over_prob"], 0.50)
        self.assertLess(tot_high["over_prob"], 0.50)
        self.assertGreater(tot_whole["push_prob"], 0.01)
        self.assertTrue(prob_to_american_odds(0.60).startswith("-"))
        self.assertTrue(prob_to_american_odds(0.40).startswith("+"))

    def test_build_full_game_projections_dedup_ws_and_arena(self) -> None:
        future_dt = (datetime.now(timezone.utc) + timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ")
        future_date = (datetime.now(timezone.utc) + timedelta(hours=12)).strftime("%Y-%m-%d")
        past_dt = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        past_date = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%d")

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            snap_file = tdir / f"slate_snapshots_{future_date}.jsonl"
            rows = [
                # Older snapshot for same game (should be superseded)
                {
                    "as_of_utc": "2026-12-17T10:00:00Z",
                    "sport": "NFL",
                    "event_slug": "nfl-sf-lac-2026-12-17",
                    "event_date": future_date,
                    "start_time": future_dt,
                    "away_team": "SF",
                    "home_team": "LAC",
                    "exp_away": 27.0,
                    "exp_home": 21.0,
                    "model_home_prob": 0.35,
                    "pm_ml_yes_bid": 0.61,
                    "pm_ml_yes_ask": 0.63,
                },
                # Newer snapshot for same game
                {
                    "as_of_utc": "2026-12-17T12:00:00Z",
                    "sport": "NFL",
                    "event_slug": "nfl-sf-lac-2026-12-17",
                    "event_date": future_date,
                    "start_time": future_dt,
                    "away_team": "SF",
                    "home_team": "LAC",
                    "exp_away": 29.2,
                    "exp_home": 20.4,
                    "margin_std": 13.4,
                    "total_std": 13.7,
                    "model_home_prob": 0.28,
                    "ml_market_slug": "aec-nfl-sf-lac-2026-12-17",
                    "spread_market_slug": "asc-nfl-sf-lac-2026-12-17-sf-10pt5",
                    "main_spread_away_line": -10.5,
                    "total_market_slug": "atc-nfl-sf-lac-2026-12-17-50pt5",
                    "main_total_line": 50.5,
                    "pm_ml_yes_bid": 0.69,
                    "pm_ml_yes_ask": 0.71,
                },
                # Past completed game (must be filtered out)
                {
                    "as_of_utc": "2026-12-15T12:00:00Z",
                    "sport": "NBA",
                    "event_slug": "nba-old-game",
                    "event_date": past_date,
                    "start_time": past_dt,
                    "away_team": "BOS",
                    "home_team": "LAL",
                    "exp_away": 112.0,
                    "exp_home": 109.0,
                    "model_home_prob": 0.45,
                },
            ]
            snap_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            arena_file = tdir / "model_arena_ledger.jsonl"
            arena_rows = [
                {
                    "status": "PENDING",
                    "event_slug": "nfl-sf-lac-2026-12-17",
                    "market_type": "ML",
                    "provider": "ensemble_3llm",
                    "side": "YES",
                    "model_prob": 0.735,
                },
                {
                    "status": "PENDING",
                    "event_slug": "nfl-sf-lac-2026-12-17",
                    "market_type": "ML",
                    "provider": "gemini",
                    "side": "NO",
                    "model_prob": 0.275,
                },
            ]
            arena_file.write_text("\n".join(json.dumps(r) for r in arena_rows) + "\n", encoding="utf-8")

            ws_books = {
                "aec-nfl-sf-lac-2026-12-17": {"yes_bid": 0.72, "yes_ask": 0.73},
                "asc-nfl-sf-lac-2026-12-17-sf-10pt5": {"yes_bid": 0.48, "yes_ask": 0.50},
            }

            out = build_full_game_projections(
                snapshots_dir=tdir,
                arena_ledger_path=arena_file,
                ws_live_books=ws_books,
                include_sharp_cache=False,
            )

        self.assertEqual(out["total_games"], 1)
        self.assertEqual(out["by_sport"], {"NFL": 1})
        g = out["games"][0]
        self.assertAlmostEqual(g["exp_away"], 29.2, places=2)
        self.assertAlmostEqual(g["proj_total"], 49.6, places=2)
        self.assertTrue(g["quote_live"])
        self.assertEqual(g["pm_ml_yes_bid"], 0.72)
        self.assertEqual(g["pm_ml_yes_ask"], 0.73)
        self.assertEqual(g["main_spread_yes_bid"], 0.48)
        self.assertIsNotNone(g["main_spread_away_prob"])
        self.assertIsNotNone(g["main_total_over_prob"])
        self.assertAlmostEqual(g["arena_ml_away"]["ensemble_3llm"], 0.735, places=3)
        # Gemini NO prob 0.275 -> YES prob 0.725
        self.assertAlmostEqual(g["arena_ml_away"]["gemini"], 0.725, places=3)

    def test_build_nfl_player_prop_projections_custom_line(self) -> None:
        rows = []
        for wk in range(1, 9):
            rows.append(
                {
                    "season": 2026,
                    "week": wk,
                    "team": "SF",
                    "opponent_team": "ARI",
                    "player_name": "George Kittle",
                    "player_norm": "george kittle",
                    "position": "TE",
                    "attempts": 0.0,
                    "completions": 0.0,
                    "passing_yards": 0.0,
                    "passing_tds": 0.0,
                    "passing_interceptions": 0.0,
                    "carries": 0.0,
                    "rushing_yards": 0.0,
                    "rushing_tds": 0.0,
                    "targets": 7.0 + (wk % 3),
                    "receptions": 5.0 + (wk % 2),
                    "receiving_yards": 52.0 + wk * 4.0,
                    "receiving_tds": 1.0 if wk % 2 == 0 else 0.0,
                    "anytime_td": 1.0 if wk % 2 == 0 else 0.0,
                    "scrimmage_yards": 52.0 + wk * 4.0,
                    "fantasy_points_ppr": 15.0 + wk * 0.5,
                }
            )
            rows.append(
                {
                    "season": 2026,
                    "week": wk,
                    "team": "LAC",
                    "opponent_team": "KC",
                    "player_name": "Justin Herbert",
                    "player_norm": "justin herbert",
                    "position": "QB",
                    "attempts": 34.0,
                    "completions": 23.0,
                    "passing_yards": 240.0 + wk * 5.0,
                    "passing_tds": 2.0,
                    "passing_interceptions": 1.0 if wk % 3 == 0 else 0.0,
                    "carries": 6.0,
                    "rushing_yards": 28.0 + wk * 2.0,
                    "rushing_tds": 0.0,
                    "targets": 0.0,
                    "receptions": 0.0,
                    "receiving_yards": 0.0,
                    "receiving_tds": 0.0,
                    "anytime_td": 0.0,
                    "scrimmage_yards": 28.0 + wk * 2.0,
                    "fantasy_points_ppr": 20.0,
                }
            )
        games = [
            {
                "sport": "NFL",
                "event_slug": "nfl-sf-lac-2026-12-17",
                "event_date": "2026-12-17",
                "start_time": "2026-12-18T01:15:00Z",
                "away_team": "SF",
                "home_team": "LAC",
                "matchup": "SF @ LAC",
                "proj_total": 50.5,
                "model_home_prob": 0.25,
            },
            {
                "sport": "NFL",
                "event_slug": "nfl-sf-kc-2026-12-24",
                "event_date": "2026-12-24",
                "start_time": "2026-12-25T01:15:00Z",
                "away_team": "SF",
                "home_team": "KC",
                "matchup": "SF @ KC",
                "proj_total": 47.5,
                "model_home_prob": 0.55,
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            p_cache = Path(td) / "nfl_player_weeks.csv"
            pd.DataFrame(rows).to_csv(p_cache, index=False)

            # Even without passing event_slug, SF must resolve to its SOONEST upcoming game (LAC, not KC)
            out = build_nfl_player_prop_projections(
                games=games,
                player_cache_path=p_cache,
                player_query="George Kittle",
                custom_prop_type="REC_YDS",
                custom_line=54.5,
            )

        self.assertEqual(out["total_players"], 1)
        p = out["players"][0]
        self.assertEqual(p["team"], "SF")
        self.assertEqual(p["opp_team"], "LAC")
        self.assertEqual(len(p["props"]), 1)
        pr = p["props"][0]
        self.assertEqual(pr["prop_type"], "REC_YDS")
        self.assertAlmostEqual(pr["line"], 54.5, places=1)
        self.assertGreater(pr["proj_mean"], 40.0)
        self.assertGreater(pr["proj_median"], 30.0)
        self.assertIn("skew_ratio", pr)
        self.assertIn("right_skew_trap", pr)
        self.assertAlmostEqual(pr["prob_over"] + pr["prob_under"], 1.0, places=3)

    def test_dashboard_projections_wiring_js_syntax_and_readonly(self) -> None:
        for token in (
            'class="nav-tabs"',
            'id="nt-proj"',
            'id="mn-proj"',
            'id="tab-proj"',
            'id="pr-calc-box"',
            'id="pr-props-calc"',
            'id="tr-matrix-tbl"',
            'id="tr-live-strip"',
            'id="tr-graded-analytics"',
            'value="ALL_3"',
            'renderTrackingMatrix',
            'id="tr-tier"',
            'all_graded_plays',
            'Awaiting Final',
            '_sportCheckBadge',
            'Check Goalie',
            'Check Injury',
            'id="dl-combined"',
            'id="dl-codex"',
            'slateDeskPlays',
            'Antigravity +EV',
            'Antigravity %',
            "/api/projections",
            "/api/projections/line",
            "/api/projections/nfl-props",
        ):
            self.assertIn(token, DASHBOARD_HTML)
        self.assertNotIn("Check Lineup", DASHBOARD_HTML)
        self.assertIn("edge-pwa-v12", PWA_SERVICE_WORKER_JS)

        # Verify embedded dashboard JS parses cleanly under node --check
        scripts = re.findall(r"<script>([\s\S]*?)</script>", DASHBOARD_HTML)
        self.assertTrue(scripts, "Expected at least one inline <script> block in DASHBOARD_HTML")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
            tf.write("\n".join(scripts))
            js_path = Path(tf.name)
        try:
            proc = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"Dashboard JS syntax error:\n{proc.stderr}")
        finally:
            js_path.unlink(missing_ok=True)

        # Strictly read-only safety check on projections_explorer.py
        src = Path("src/betting_analyst/projections_explorer.py").read_text(encoding="utf-8")
        for forbidden in ("place_order", "cancel_order", "POLYMARKET_LIVE_TRADING", "pm_us_trade"):
            self.assertNotIn(forbidden, src)

    def test_active_model_grouping_and_post_start_clv_guard(self) -> None:
        from unittest.mock import patch
        from betting_analyst.dashboard import build_dashboard_payload
        from betting_analyst.pm_us_paper import capture_closing_prices

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            ledgers = tdir / "ledgers"
            ledgers.mkdir()
            reports = tdir / "reports"
            reports.mkdir()
            bot_state = tdir / "bot_state"
            bot_state.mkdir()

            # 1) Pre-tipoff CLV capture skips already-started games
            started_time = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
            future_time = (datetime.now(timezone.utc) + timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
            ldg_file = ledgers / "ncaab_paper_ledger.jsonl"
            pending_rows = [
                {
                    "trade_id": "t_started",
                    "status": "PENDING",
                    "market_slug": "tsc-started",
                    "side": "YES",
                    "price_paid": 0.50,
                    "effective_cost": 0.51,
                    "start_time": started_time,
                    "closing_yes_bid": 0.49,
                    "closing_yes_ask": 0.51,
                },
                {
                    "trade_id": "t_future",
                    "status": "PENDING",
                    "market_slug": "tsc-future",
                    "side": "YES",
                    "price_paid": 0.50,
                    "effective_cost": 0.51,
                    "start_time": future_time,
                },
            ]
            ldg_file.write_text("\n".join(json.dumps(r) for r in pending_rows) + "\n", encoding="utf-8")
            with patch("betting_analyst.pm_us_paper.PolymarketUS", return_value=object()), patch(
                "betting_analyst.pm_us_paper._fetch_pm_us_bbo_and_depth",
                return_value=(0.55, 0.57, 1000.0, {}),
            ):
                n_upd = capture_closing_prices(ldg_file)
            self.assertEqual(n_upd, 1)
            after = [json.loads(ln) for ln in ldg_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(after[0]["closing_yes_bid"], 0.49)  # untouched (already started)
            self.assertEqual(after[1]["closing_yes_bid"], 0.55)  # updated (pre-tipoff)

            # 2) Dashboard payload tags active vs retired models and excludes legacy post-start CLV
            settled_rows = [
                {
                    "trade_id": "s_active_post_clv",
                    "model_version": "ncaab_v8",
                    "sport": "NCAAB",
                    "event_date": "2026-12-16",
                    "start_time": "2026-12-17T00:00:00Z",
                    "closing_captured_utc": "2026-12-17T01:12:04Z",
                    "market_slug": "tsc-post-start",
                    "market_type": "TOTAL",
                    "side": "NO",
                    "price_paid": 0.49,
                    "effective_cost": 0.507,
                    "maker_bid_price": 0.48,
                    "closing_yes_bid": 0.90,
                    "closing_yes_ask": 0.98,
                    "clv_cents": -44.74,
                    "maker_clv_cents": -42.0,
                    "status": "LOST",
                    "confidence_tier": "A (Solid)",
                    "paper_stake_usd": 10.0,
                    "paper_pnl_usd": -10.0,
                    "maker_paper_pnl_usd": -10.0,
                },
                {
                    "trade_id": "s_retired_pre_clv",
                    "model_version": "ncaab_v2",
                    "sport": "NCAAB",
                    "event_date": "2026-12-09",
                    "start_time": "2026-12-10T01:00:00Z",
                    "closing_captured_utc": "2026-12-10T00:30:00Z",
                    "market_slug": "tsc-pre-start",
                    "market_type": "TOTAL",
                    "side": "YES",
                    "price_paid": 0.48,
                    "effective_cost": 0.495,
                    "maker_bid_price": 0.47,
                    "closing_yes_bid": 0.52,
                    "closing_yes_ask": 0.54,
                    "clv_cents": 3.5,
                    "maker_clv_cents": 6.0,
                    "status": "WON",
                    "confidence_tier": "A (Solid)",
                    "paper_stake_usd": 10.0,
                    "paper_pnl_usd": 10.2,
                    "maker_paper_pnl_usd": 11.2,
                },
            ]
            ldg_file.write_text("\n".join(json.dumps(r) for r in settled_rows) + "\n", encoding="utf-8")
            payload = build_dashboard_payload(
                ledger_dir=ledgers,
                reports_dir=reports,
                bot_state_dir=bot_state,
                configs_dir=Path("configs/models"),
                include_account=False,
            )
            self.assertIn("ncaab_v8", payload["active_models"])
            self.assertNotIn("ncaab_v2", payload["active_models"])
            by_id = {g["trade_id"]: g for g in payload["graded_plays"]}
            self.assertTrue(by_id["s_active_post_clv"]["is_active_model"])
            self.assertTrue(by_id["s_active_post_clv"]["clv_post_start_excluded"])
            self.assertIsNone(by_id["s_active_post_clv"]["clv_cents"])
            self.assertIsNone(by_id["s_active_post_clv"]["closing_side_price"])
            self.assertFalse(by_id["s_retired_pre_clv"]["is_active_model"])
            self.assertEqual(by_id["s_retired_pre_clv"]["clv_cents"], 3.5)

    def test_kenpom_csv_no_collision_and_full_aliases(self) -> None:
        from betting_analyst.ncaab_data import (
            build_team_matcher,
            load_optional_kenpom_csv,
            resolve_ncaab_team,
        )

        known = [
            "Texas A&M",
            "Texas A&M-Corpus Christi",
            "USC",
            "South Carolina Upstate",
            "Pennsylvania",
            "Penn St.",
            "App St.",
            "Florida International",
            "Hawai'i",
            "San José St.",
            "Queens University",
            "Loyola Maryland",
            "Seattle U",
            "SE Louisiana",
            "UAlbany",
            "American University",
            "IU Indianapolis",
            "Duke",
        ]
        rows = [
            ("Texas A&M", 119.12, 95.75, 76.81, 23.38),
            ("Texas A&M Corpus Chris", 103.39, 106.91, 68.91, -3.53),
            ("USC", 118.00, 94.36, 70.00, 23.64),
            ("USC Upstate", 95.00, 112.81, 69.00, -17.81),
            ("Penn", 104.00, 103.28, 68.00, 0.72),
            ("Penn St.", 110.00, 103.98, 69.00, 6.02),
            ("Appalachian St.", 105.00, 103.56, 66.00, 1.44),
            ("FIU", 101.00, 106.10, 70.00, -5.10),
            ("Hawaii", 104.00, 104.06, 67.00, -0.06),
            ("San Jose St.", 105.00, 104.50, 65.00, 0.50),
            ("Queens", 103.00, 106.36, 72.00, -3.36),
            ("Loyola MD", 94.00, 113.45, 67.00, -19.45),
            ("Seattle", 109.00, 100.66, 67.00, 8.34),
            ("Southeastern Louisiana", 99.00, 109.40, 68.00, -10.40),
            ("Albany", 92.00, 113.41, 69.00, -21.41),
            ("American", 103.00, 104.46, 64.00, -1.46),
            ("IU Indy", 97.00, 106.74, 70.00, -9.74),
            # Unknown non-D1 school starting with "Duke" must NOT overwrite Duke
            ("Duke Prep Academy", 80.00, 120.00, 65.00, -40.00),
            ("Duke", 122.00, 92.00, 68.00, 30.00),
        ]
        with tempfile.TemporaryDirectory() as td:
            kp_csv = Path(td) / "kenpom_ratings.csv"
            lines = ["TeamName,AdjOE,AdjDE,AdjTempo,AdjEM"] + [
                f"{n},{o},{d},{t},{em}" for n, o, d, t, em in rows
            ]
            kp_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
            kp = load_optional_kenpom_csv(kp_csv, known)

        self.assertAlmostEqual(kp["Texas A&M"]["kp_adjem"], 23.38, places=2)
        self.assertAlmostEqual(kp["Texas A&M-Corpus Christi"]["kp_adjem"], -3.53, places=2)
        self.assertAlmostEqual(kp["USC"]["kp_adjem"], 23.64, places=2)
        self.assertAlmostEqual(kp["South Carolina Upstate"]["kp_adjem"], -17.81, places=2)
        self.assertAlmostEqual(kp["Pennsylvania"]["kp_adjem"], 0.72, places=2)
        self.assertAlmostEqual(kp["Penn St."]["kp_adjem"], 6.02, places=2)
        self.assertAlmostEqual(kp["Duke"]["kp_adjem"], 30.00, places=2)
        for team in (
            "App St.", "Florida International", "Hawai'i", "San José St.",
            "Queens University", "Loyola Maryland", "Seattle U", "SE Louisiana",
            "UAlbany", "American University", "IU Indianapolis",
        ):
            self.assertIn(team, kp, f"Missing expected KenPom mapping for {team}")

        # Mascot prefix resolution still works for broadcast/Polymarket names
        matcher = build_team_matcher(known)
        self.assertEqual(resolve_ncaab_team("Duke Blue Devils", matcher), "Duke")
        self.assertEqual(resolve_ncaab_team("Texas A&M Aggies", matcher), "Texas A&M")

    def test_nhl_api_paginated_query_whitelist(self) -> None:
        from unittest.mock import MagicMock, patch
        from betting_analyst.stage3_ingest import _fetch_nhl_api_paginated

        calls: list[dict] = []

        def fake_get(url, params=None, timeout=None):
            calls.append({"url": url, "params": dict(params or {})})
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            resp.json.return_value = {"data": [{"gameId": 1, "teamId": 10}], "total": 1}
            return resp

        with patch("requests.get", side_effect=fake_get):
            rows_team = _fetch_nhl_api_paginated("team/summary", (20262027,), page_size=500)
            rows_goalie = _fetch_nhl_api_paginated("goalie/summary", (20262027,), page_size=200)

        self.assertEqual(len(rows_team), 1)
        self.assertEqual(len(rows_goalie), 1)
        self.assertEqual(calls[0]["params"]["limit"], 100)
        self.assertEqual(calls[0]["params"]["cayenneExp"], "gameTypeId=2 and seasonId<=20262027 and seasonId>=20262027")
        self.assertIn('"property":"teamId"', calls[0]["params"]["sort"])
        self.assertEqual(calls[1]["params"]["limit"], 100)
        self.assertIn('"property":"playerId"', calls[1]["params"]["sort"])

    def test_espn_neutral_site_detection(self) -> None:
        from unittest.mock import MagicMock, patch
        from betting_analyst.pregame_intel import (
            _NEUTRAL_MEM_CACHE,
            fetch_espn_neutral_site_pairs,
            is_neutral_site_game,
        )

        _NEUTRAL_MEM_CACHE.clear()
        fake_payload = {
            "events": [
                {
                    "competitions": [
                        {
                            "neutralSite": True,
                            "competitors": [
                                {"team": {"location": "North Carolina", "displayName": "North Carolina Tar Heels"}},
                                {"team": {"location": "Kentucky", "displayName": "Kentucky Wildcats"}},
                            ],
                        }
                    ]
                },
                {
                    "competitions": [
                        {
                            "neutralSite": False,
                            "competitors": [
                                {"team": {"location": "High Point", "displayName": "High Point Panthers"}},
                                {"team": {"location": "LSU", "displayName": "LSU Tigers"}},
                            ],
                        }
                    ]
                },
            ]
        }

        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = fake_payload
        with tempfile.TemporaryDirectory() as td, patch("requests.get", return_value=resp):
            pairs = fetch_espn_neutral_site_pairs(
                "NCAAB",
                ["2026-12-19"],
                known_teams=["North Carolina", "Kentucky", "High Point", "LSU"],
                cache_dir=td,
            )
        self.assertTrue(is_neutral_site_game("NCAAB", "2026-12-19", "North Carolina", "Kentucky", pairs))
        self.assertTrue(is_neutral_site_game("NCAAB", "2026-12-19", "Kentucky", "North Carolina", pairs))
        self.assertFalse(is_neutral_site_game("NCAAB", "2026-12-19", "High Point", "LSU", pairs))


if __name__ == "__main__":
    unittest.main()
