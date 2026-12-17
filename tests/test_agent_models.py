"""Agent Models view: Antigravity vs Claude Code vs Codex (read-only)."""

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from betting_analyst.agent_models import (
    build_agent_models,
    build_claude,
    build_codex,
    claude_board_records,
    merge_agent_plays,
    parse_leaderboard,
)
from betting_analyst.dashboard import DASHBOARD_HTML, build_dashboard_payload

BRIEF = """# Quant Lab V2 - Shared Live Research Brief
_Updated: 2026-12-16T21:03:16Z_

## Current Leaderboard (Dev Walk-Forward)
### NFL
- `claude-nfl-r1-v1` (claude / claude_nfl_r1_v1): LL=0.61789 | Brier=0.21465 | ECE=0.00971 | N=1046
- `incumbent-nfl-nfl_v4-baseline` (incumbent / nfl_v4): LL=0.61835 | Brier=0.21482 | ECE=0.0193 | N=1046
- `openai-nfl-r1-v1` (openai / openai_nfl_r1_v1): LL=0.61837 | Brier=0.21483 | ECE=0.016 | N=1046
### NCAAF
- `gemini-ncaaf-r1-v1` (gemini / gemini_ncaaf_r1_v1): LL=0.53084 | Brier=0.17934 | ECE=0.01542 | N=2407
- `incumbent-ncaaf-ncaaf_v1-baseline` (incumbent / ncaaf_v1): LL=0.53469 | Brier=0.18056 | ECE=0.01429 | N=2407

## Shared Discoveries & Do-Not-Repeat Notes
- `not-a-leaderboard-row` (claude / x): LL=0.1 | Brier=0.1 | ECE=0.1 | N=1
"""


def _board() -> dict:
    mk = lambda verdict, fair_edge: {  # noqa: E731
        "type": "ML", "pick": "LAC", "slug": "aec-nfl-sf-lac-2026-12-17", "side": "YES", "line": None,
        "model": 0.6, "ask": 0.55, "bid": 0.54, "fee": 0.01, "edge": 0.03, "maker_bid": 0.54,
        "maker_edge": 0.05, "fair_edge": fair_edge, "verdict": verdict,
    }
    return {
        "generated_utc": "2026-12-16T22:31:59Z",
        "model": {"NFL": "claude_v1", "NBA": "claude_v2"},
        "sports": {
            "NFL": {"games": [{
                "sport": "NFL", "start_utc": "2026-12-18T01:15:00Z", "away": "SF", "home": "LAC", "version": "claude_v1",
                "markets": [mk("VALUE", 0.02), mk("LEAN", 0.01), mk("NO_EDGE", -0.02), mk("MODEL_ONLY", None)],
            }]},
        },
        "market_test": {
            "NFL": {"version": "claude_v1", "n": 1046, "model": 0.61906, "close": 0.60598, "weight": 0,
                    "polymarket": {"n": 212, "roi_pct": 3.67, "ci95_pct": [-8.4, 16.31]}},
        },
        "record": {"NFL": {"finished_games": 0, "paper": {}}},
        "maker": {"size": 100.0, "since": "2026-12-16T19:53:00Z",
                  "groups": {"agrees": {"waiting": 5, "checked": 2, "filled": 1, "missed": 0, "fills": {"roi_pct": None}}}},
        "errors": {},
    }


class LeaderboardParseTests(unittest.TestCase):
    def test_parses_rows_maps_agents_and_deltas(self) -> None:
        lb = parse_leaderboard(BRIEF)
        self.assertEqual(sorted(lb), ["NCAAF", "NFL"])
        nfl = {r["agent"]: r for r in lb["NFL"]}
        self.assertEqual(set(nfl), {"claude", "incumbent", "codex"})
        self.assertAlmostEqual(nfl["claude"]["delta_ll"], -0.00046, places=5)
        self.assertAlmostEqual(nfl["codex"]["delta_ll"], 0.00002, places=5)
        self.assertEqual(lb["NCAAF"][0]["agent"], "antigravity")
        self.assertEqual(lb["NFL"][0]["agent"], "claude")  # sorted best log loss first

    def test_rows_after_leaderboard_section_are_ignored(self) -> None:
        lb = parse_leaderboard(BRIEF)
        self.assertFalse(any(r["id"] == "not-a-leaderboard-row" for rows in lb.values() for r in rows))


class ClaudeLaneTests(unittest.TestCase):
    def test_board_becomes_models_and_value_lean_plays_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            Path(td, "claude_v1_board.json").write_text(json.dumps(_board()), encoding="utf-8")
            out, src = build_claude(Path(td), {})
        self.assertTrue(src["ok"])
        self.assertEqual(out["updated_utc"], "2026-12-16T22:31:59Z")
        nfl = next(m for m in out["models"] if m["sport"] == "NFL")
        self.assertAlmostEqual(nfl["gap_vs_close"], 0.01308, places=5)
        self.assertEqual(nfl["pm_n"], 212)
        self.assertEqual([p["tag"] for p in out["plays"]], ["VALUE", "LEAN"])  # best edge first, no NO_EDGE/MODEL_ONLY
        self.assertAlmostEqual(out["plays"][0]["edge_pct"], 2.0)
        self.assertEqual(out["record"]["settled"], 0)
        self.assertEqual(out["record"]["pending"], 1)
        self.assertEqual(out["maker"]["groups"]["agrees"]["waiting"], 5)

    def test_missing_board_degrades_without_raising(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out, src = build_claude(Path(td), {})
        self.assertFalse(src["ok"])
        self.assertEqual(out["plays"], [])
        self.assertTrue(out["notes"])

    def test_corrupt_board_degrades_without_raising(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            Path(td, "claude_v1_board.json").write_text("{not json", encoding="utf-8")
            out, src = build_claude(Path(td), {})
        self.assertFalse(src["ok"])
        self.assertEqual(out["models"], [])


class CodexLaneTests(unittest.TestCase):
    def test_codex_has_challengers_findings_and_no_plays(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            Path(td, "findings.jsonl").write_text(
                json.dumps({"provider": "openai", "sport": "NFL", "verdict": "NULL", "do_not_repeat": True,
                            "timestamp_utc": "2026-12-16T10:00:00Z", "summary": "L2 halved, no gain"}) + "\n"
                + json.dumps({"provider": "claude", "sport": "NFL", "verdict": "NULL", "summary": "other"}) + "\n"
                + "garbage line\n",
                encoding="utf-8",
            )
            out = build_codex(Path(td), parse_leaderboard(BRIEF))
        self.assertEqual(out["plays"], [])
        self.assertEqual(out["plays_total"], 0)
        self.assertEqual([m["sport"] for m in out["models"]], ["NFL"])
        self.assertEqual(len(out["findings"]), 1)
        self.assertTrue(out["findings"][0]["do_not_repeat"])


class CombinedPayloadTests(unittest.TestCase):
    def test_three_agents_comparison_and_json_safe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shared, reports = Path(td, "shared"), Path(td, "reports")
            shared.mkdir()
            reports.mkdir()
            (shared / "shared_brief.md").write_text(BRIEF, encoding="utf-8")
            (reports / "claude_v1_board.json").write_text(json.dumps(_board()), encoding="utf-8")
            am = build_agent_models(
                by_model_clean={"nba_v6": {"settled": 4, "pending": 1, "win_rate_pct": 50.0, "units_net": 1.2}},
                model_configs=[{"model_version": "nba_v6", "sport": "NBA", "min_ev_pct": 2.0}],
                model_plays=[
                    {"sport": "NBA", "model_version": "nba_v6", "matchup": "A @ B", "fee_adj_ev_pct": 3.0},
                    {"sport": "NBA", "model_version": "nba_v6", "matchup": "C @ D", "fee_adj_ev_pct": 9.0},
                ],
                clean_summary={"settled": 4, "wins": 2, "losses": 2, "units_net": 1.2},
                reports_dir=reports,
                shared_dir=shared,
            )
        json.dumps(am)
        self.assertTrue(am["read_only"])
        self.assertEqual([a["id"] for a in am["agents"]], ["antigravity", "claude", "codex"])
        ag = am["agents"][0]
        self.assertEqual(ag["models"][0]["settled"], 4)
        self.assertEqual([p["matchup"] for p in ag["plays"]], ["C @ D", "A @ B"])  # sorted by edge desc
        nfl = next(r for r in am["comparison"] if r["sport"] == "NFL")
        self.assertEqual(nfl["best_agent"], "claude")
        self.assertIsNone(nfl["agents"]["antigravity"])
        self.assertEqual(nfl["incumbent"]["model_id"], "nfl_v4")
        self.assertTrue(all(s["ok"] for s in am["sources"]))

    def test_no_sources_at_all_still_returns_three_agents(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            am = build_agent_models(reports_dir=Path(td, "none"), shared_dir=Path(td, "none2"))
        self.assertEqual(len(am["agents"]), 3)
        self.assertEqual(am["comparison"], [])
        self.assertFalse(any(s["ok"] for s in am["sources"]))

    def test_module_is_read_only_and_never_trades(self) -> None:
        src = Path(__file__).resolve().parents[1].joinpath("src", "betting_analyst", "agent_models.py").read_text(encoding="utf-8")
        import re

        for banned in ("pm_us_trade", "pm_us_bot", "POLYMARKET_LIVE_TRADING", "import requests", "urllib", "socket", "subprocess"):
            self.assertNotIn(banned, src, banned)
        self.assertIsNone(re.search(r"\.write_(text|bytes)\(|\.write\(|open\([^)]*[\"'](w|a|x)", src), "module must not write")


class DashboardWiringTests(unittest.TestCase):
    def test_overview_payload_contains_agent_models(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ldg, rep, bot = Path(td, "l"), Path(td, "r"), Path(td, "b")
            for d in (ldg, rep, bot):
                d.mkdir()
            payload = build_dashboard_payload(ledger_dir=ldg, reports_dir=rep, bot_state_dir=bot)
        self.assertIn("agent_models", payload)
        self.assertEqual(len(payload["agent_models"]["agents"]), 3)
        json.dumps(payload["agent_models"])

    def test_html_has_agents_tab_nav_and_renderer(self) -> None:
        for token in ('id="tab-agents"', 'id="nt-agents"', 'id="mn-agents"', "function renderAgents()", "showTab('agents')"):
            self.assertIn(token, DASHBOARD_HTML)
        self.assertNotIn("/api/order", DASHBOARD_HTML.split('id="tab-agents"')[1].split('id="tab-record"')[0])


def _fresh_board(*, age_hours: float = 0.0, verdict: str = "VALUE", sport: str = "NBA", anchor: bool = True) -> dict:
    now = datetime.now(timezone.utc)
    start = (now + timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    mk = lambda slug, v, model, fair: {  # noqa: E731
        "type": "ML", "pick": "BBB", "slug": slug, "side": "YES", "line": None, "model": model,
        "ask": 0.50, "bid": 0.49, "fee": 0.0174, "edge": 0.0, "maker_bid": 0.49, "maker_edge": 0.0,
        "fair": fair, "fair_edge": 0.05, "verdict": v,
    }
    return {
        "generated_utc": (now - timedelta(hours=age_hours)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {sport: "claude_v2"},
        "sports": {sport: {"games": [{
            "sport": sport, "start_utc": start, "away": "AAA", "home": "BBB", "version": "claude_v2",
            "markets": [
                mk("aec-nba-aaa-bbb-2099-01-01", verdict, 0.40, 0.60),       # model says no, Pinnacle anchor says yes
                mk("aec-nba-aaa-ccc-2099-01-01", "MODEL_ONLY", 0.80, 0.60),  # not a Claude VALUE/LEAN tag -> excluded
            ],
        }]}},
        "market_test": {sport: {"version": "claude_v2", "n": 10, "model": 0.6, "close": 0.59, "weight": 0, "anchor": anchor or None}},
        "record": {}, "maker": {}, "errors": {},
    }


class AgentPlaysIntoEdgeTests(unittest.TestCase):
    def _recs(self, board: dict, **kw):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "claude_v1_board.json").write_text(json.dumps(board), encoding="utf-8")
            return claude_board_records(td, **kw)

    def test_only_claude_value_lean_markets_become_records(self) -> None:
        recs = self._recs(_fresh_board())
        self.assertEqual([r["market_slug"] for r in recs], ["aec-nba-aaa-bbb-2099-01-01"])
        r = recs[0]
        self.assertEqual((r["agent"], r["agent_name"], r["source"]), ("claude", "Claude Code", "claude_board"))
        self.assertEqual(r["side"], "YES")
        self.assertEqual(r["selection"], "BBB ML (YES)")
        self.assertAlmostEqual(r["market_mid_prob"], 0.495)

    def test_anchored_sport_uses_pinnacle_fair_not_model(self) -> None:
        r = self._recs(_fresh_board(anchor=True))[0]
        self.assertEqual(r["prob_source"], "pinnacle_anchor")
        self.assertAlmostEqual(r["raw_model_prob"], 0.60)
        self.assertAlmostEqual(r["model_prob_original"], 0.40)

    def test_unanchored_sport_uses_model(self) -> None:
        r = self._recs(_fresh_board(anchor=False))[0]
        self.assertEqual(r["prob_source"], "model")
        self.assertAlmostEqual(r["raw_model_prob"], 0.40)

    def test_stale_or_bad_board_yields_nothing(self) -> None:
        self.assertEqual(self._recs(_fresh_board(age_hours=7)), [])
        self.assertEqual(self._recs({"generated_utc": "not-a-date", "sports": {}}), [])
        self.assertEqual(claude_board_records("/nonexistent/dir"), [])

    def test_merge_drops_slug_collisions_and_reranks(self) -> None:
        base = [{"market_slug": "a", "side": "NO", "signal_rank": 3, "fee_adj_ev_pct": 5.0, "value_score": 1}]
        extra = [
            {"market_slug": "a", "side": "YES", "signal_rank": 9, "fee_adj_ev_pct": 99.0, "value_score": 9},  # collides -> dropped
            {"market_slug": "b", "side": "YES", "signal_rank": 4, "fee_adj_ev_pct": 2.0, "value_score": 1},
        ]
        merged, added = merge_agent_plays(base, extra)
        self.assertEqual(added, 1)
        self.assertEqual([x["market_slug"] for x in merged], ["b", "a"])  # sorted by signal_rank desc
        self.assertEqual([x["rank"] for x in merged], [1, 2])
        self.assertEqual(base[0]["side"], "NO")  # the existing Antigravity play is never re-pointed

    def test_payload_surfaces_claude_play_labelled_and_keeps_antigravity_lane_clean(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ldg, rep, bot = Path(td, "l"), Path(td, "r"), Path(td, "b")
            for d in (ldg, rep, bot):
                d.mkdir()
            (rep / "claude_v1_board.json").write_text(json.dumps(_fresh_board()), encoding="utf-8")
            payload = build_dashboard_payload(ledger_dir=ldg, reports_dir=rep, bot_state_dir=bot)
        claude = [p for p in payload["model_plays"] if p.get("agent") == "claude"]
        self.assertEqual(len(claude), 1)
        self.assertEqual(claude[0]["agent_name"], "Claude Code")
        self.assertEqual(claude[0]["prob_source"], "pinnacle_anchor")
        self.assertEqual(claude[0]["market_slug"], "aec-nba-aaa-bbb-2099-01-01")
        self.assertEqual([p["rank"] for p in payload["model_plays"]], list(range(1, len(payload["model_plays"]) + 1)))
        agents = {a["id"]: a for a in payload["agent_models"]["agents"]}
        self.assertEqual(agents["claude"]["live_in_edge"], 1)
        self.assertEqual(agents["claude"]["status"], "LIVE_IN_EDGE")
        self.assertEqual(agents["antigravity"]["plays_total"], 0)  # Claude's play is not counted as Antigravity's

    def test_payload_without_board_has_no_agent_plays(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ldg, rep, bot = Path(td, "l"), Path(td, "r"), Path(td, "b")
            for d in (ldg, rep, bot):
                d.mkdir()
            payload = build_dashboard_payload(ledger_dir=ldg, reports_dir=rep, bot_state_dir=bot)
        self.assertFalse([p for p in payload["model_plays"] if p.get("agent")])
        self.assertEqual({a["id"]: a["live_in_edge"] for a in payload["agent_models"]["agents"]}["claude"], 0)

    def test_html_shows_agent_badge(self) -> None:
        self.assertIn("p.agent_name", DASHBOARD_HTML)
        self.assertIn("agentBadge", DASHBOARD_HTML)


if __name__ == "__main__":
    unittest.main()
