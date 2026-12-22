"""Regression tests for live NCAAF (College Football) integration across all 3 models, comparison, and dashboard."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from betting_analyst import comparison as cmp_mod
from betting_analyst import pm_us_paper as paper
from betting_analyst import projections_explorer as pe
from betting_analyst.dashboard import DASHBOARD_HTML
from betting_analyst.ncaaf_data import build_leak_free_ncaaf_features, resolve_ncaaf_team
from betting_analyst.sharp_consensus import PINNACLE_LEAGUE_IDS


class TestNCAAFLiveIntegration(unittest.TestCase):
    def test_ncaaf_registries_and_dashboard_selectors(self) -> None:
        self.assertIn("NCAAF", paper.SUPPORTED_SPORTS)
        self.assertEqual(paper.SPORT_SERIES_MAP["NCAAF"], "225")
        self.assertEqual(paper.DEFAULT_SPORT_CONFIGS["NCAAF"].name, "ncaaf_v4.json")
        self.assertTrue(paper.DEFAULT_SPORT_CONFIGS["NCAAF"].exists())
        self.assertEqual(paper.SPORT_CACHE_FILES["NCAAF"], "ncaaf_games.csv")
        self.assertEqual(PINNACLE_LEAGUE_IDS["NCAAF"], 880)
        self.assertIn("NCAAF", cmp_mod.SPORTS)
        self.assertIn("NCAAF", pe.DEFAULT_SPORT_STDS)
        self.assertIn("['ALL','NFL','NCAAF','NBA','NHL','NCAAB']", DASHBOARD_HTML)
        self.assertIn('<option value="NCAAF">NCAAF</option>', DASHBOARD_HTML)

    def test_resolve_ncaaf_team_for_all_bowl_and_cfp_matchups(self) -> None:
        known = {
            "IOWA", "TENN", "BOIS", "TEX", "TTU", "MIA", "APP", "MTSU",
            "WMU", "TXST", "DEL", "M-OH", "TOL", "GASO", "ASU", "WASH",
            "UL", "JVST", "UTSA", "AFA", "STAN", "ORST", "LIB", "UNM",
            "WYO", "TULN", "SDSU", "UNLV", "UVA", "NU", "IU", "BYU", "UGA", "ND",
        }
        cases = {
            "Iowa": "IOWA",
            "Tennessee": "TENN",
            "Boise State": "BOIS",
            "University of Texas": "TEX",
            "Texas Tech": "TTU",
            "Miami (FL)": "MIA",
            "Miami (OH)": "M-OH",
            "Appalachian State": "APP",
            "Middle Tennessee": "MTSU",
            "Western Michigan": "WMU",
            "Texas State": "TXST",
            "Delaware": "DEL",
            "Toledo": "TOL",
            "Georgia Southern": "GASO",
            "Arizona State": "ASU",
            "Washington": "WASH",
            "Louisiana": "UL",
            "Jacksonville State": "JVST",
            "UTSA": "UTSA",
            "Air Force": "AFA",
            "Stanford": "STAN",
            "Oregon State": "ORST",
            "Liberty": "LIB",
            "New Mexico": "UNM",
            "Wyoming": "WYO",
            "Tulane": "TULN",
            "San Diego State": "SDSU",
            "UNLV": "UNLV",
            "Virginia": "UVA",
            "Northwestern": "NU",
            "Indiana": "IU",
            "BYU": "BYU",
        }
        for label, expected in cases.items():
            got = resolve_ncaaf_team(label, known)
            self.assertEqual(got, expected, f"Failed to resolve NCAAF team {label!r}: got {got!r}, expected {expected!r}")

    def test_ncaaf_leak_free_features_and_projections_overlay(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "game_id": f"2026_2_{w:02d}_{i}",
                    "season": 2026,
                    "week": w,
                    "is_postseason": 0,
                    "game_date": f"2026-09-{w:02d}",
                    "home_team": ht,
                    "away_team": at,
                    "home_score": hs,
                    "away_score": as_,
                    "home_win": int(hs > as_),
                    "margin_home": hs - as_,
                    "total_points": hs + as_,
                    "neutral_site": 0,
                    "is_conference_game": 1,
                    "market_spread_home": -3.5,
                    "market_total": 51.5,
                }
                for w, (i, ht, at, hs, as_) in enumerate(
                    [
                        (1, "TENN", "IOWA", 31.0, 20.0),
                        (2, "TEX", "BOIS", 38.0, 17.0),
                        (3, "MIA", "TTU", 34.0, 27.0),
                        (4, "IOWA", "BOIS", 24.0, 14.0),
                        (5, "TENN", "TEX", 27.0, 31.0),
                    ],
                    start=1,
                )
            ]
        )
        mock_cfbd = {
            "available": True,
            "talent": {(2026, "TENN"): 886.0, (2026, "IOWA"): 723.0, (2026, "TEX"): 985.0, (2026, "BOIS"): 641.0},
            "returning": {(2026, "TENN"): 0.55, (2026, "IOWA"): 0.62, (2026, "TEX"): 0.58, (2026, "BOIS"): 0.49},
            "prior_sp": {
                (2026, "TENN"): (15.0, 33.0, 18.0),
                (2026, "IOWA"): (19.7, 30.0, 10.3),
                (2026, "TEX"): (16.2, 35.0, 18.8),
                (2026, "BOIS"): (3.1, 28.0, 24.9),
            },
            "p4_teams": {"TENN", "IOWA", "TEX", "MIA", "TTU"},
            "ppa_by_game": {
                ("1", "TENN"): {"off_overall": 0.25, "off_pass": 0.30, "off_rush": 0.18, "def_overall": 0.05, "def_pass": 0.06, "def_rush": 0.04},
                ("1", "IOWA"): {"off_overall": 0.05, "off_pass": 0.06, "off_rush": 0.04, "def_overall": 0.25, "def_pass": 0.30, "def_rush": 0.18},
            },
            "lines_by_game": {},
        }
        feat_df, snaps = build_leak_free_ncaaf_features(raw, cfbd=mock_cfbd)
        self.assertEqual(len(feat_df), 5)
        cfg = paper.load_model_config(paper.DEFAULT_SPORT_CONFIGS["NCAAF"])
        for feat_col in cfg["features"]:
            if str(feat_col).startswith(("kalman_", "k3_")):
                continue
            self.assertIn(feat_col, feat_df.columns, f"Missing ncaaf_v4 feature column: {feat_col}")
        self.assertIn("TENN", snaps)
        self.assertEqual(snaps["TENN"]["prior_games"], 2)
        self.assertAlmostEqual(snaps["TENN"]["talent"], 8.86, places=2)
        self.assertEqual(snaps["BOIS"]["is_p4"], 0)
        self.assertEqual(snaps["TEX"]["is_p4"], 1)
        state = paper._build_latest_sport_state(feat_df, "NCAAF", cfg)
        self.assertIn("TENN", state["snaps"])
        self.assertIn("IOWA", state["snaps"])
        self.assertIsNotNone(state.get("kalman_state"))
        self.assertIsNotNone(state.get("k3_state"))

        # Verify live projection with ncaaf_v4 features (incl. Kalman + 3-Signal k3) produces finite probabilities and scores
        from betting_analyst.model_lab import ConfigurableEnsemble
        train_big = pd.concat([feat_df] * 12, ignore_index=True)
        ens = ConfigurableEnsemble(cfg).fit(train_big)
        self.assertIn("kalman_net_diff", ens.feature_cols)
        self.assertIn("k3_sc_m", ens.feature_cols)
        proj = paper._project_sport_matchup(
            "NCAAF",
            "TENN",
            "IOWA",
            "2026-12-19",
            False,
            train_big,
            ens,
            state,
            cfg,
            spread_lines_home=[-5.5],
            total_lines=[47.5],
            seed=42,
        )
        self.assertGreater(proj["hybrid_home_prob"], 0.05)
        self.assertLess(proj["hybrid_home_prob"], 0.95)
        self.assertGreater(proj["exp_home"], 5.0)
        self.assertGreater(proj["exp_away"], 5.0)

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            snaps_dir = tdir / "snapshots"
            snaps_dir.mkdir()
            comp_p = tdir / "latest.json"
            comp_p.write_text(
                json.dumps(
                    {
                        "generated": "2026-12-19T14:30:00Z",
                        "games": [
                            {
                                "sport": "NCAAF",
                                "slug": "cfb-iowa-tenn-2099-12-19",
                                "date": "2099-12-19",
                                "start": "2099-12-19T17:00:00Z",
                                "away": "Iowa",
                                "home": "Tennessee",
                                "neutral": False,
                                "checked": "2026-12-19T14:30:00Z",
                                "versions": {"original": "ncaaf_v1", "codex": "openai_ncaaf_r1_v1", "claude": "claude_cfb_v1"},
                                "markets": [
                                    {
                                        "market_type": "ML",
                                        "main": "posted",
                                        "slug": "aec-cfb-iowa-tenn-2099-12-19",
                                        "line": None,
                                        "bid": 0.365,
                                        "ask": 0.370,
                                        "probabilities": {"original": 0.35, "codex": 0.34, "claude": 0.36},
                                    },
                                    {
                                        "market_type": "SPREAD",
                                        "main": "posted",
                                        "slug": "aec-cfb-iowa-tenn-sp",
                                        "line": 5.5,
                                        "bid": 0.49,
                                        "ask": 0.51,
                                        "probabilities": {"original": 0.51, "codex": 0.50, "claude": 0.52},
                                    },
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            out = pe.build_full_game_projections(
                snapshots_dir=snaps_dir,
                arena_ledger_path=tdir / "missing_arena.jsonl",
                comparison_path=comp_p,
                include_sharp_cache=False,
            )
            self.assertEqual(out["by_sport"].get("NCAAF"), 1)
            g0 = out["games"][0]
            self.assertEqual(g0["sport"], "NCAAF")
            self.assertAlmostEqual(g0["model_away_prob"], 0.35, places=3)
            self.assertAlmostEqual(g0["main_spread_away_line"], 5.5, places=1)


if __name__ == "__main__":
    unittest.main()
