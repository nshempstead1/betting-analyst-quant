"""Offline unit tests for live pre-game feeds:
  1. DailyFaceoff NHL confirmed/likely starting goalie overrides (including rested backups)
  2. NCAAF outdoor kickoff weather drag vs indoor domes + injury notes
  3. Official KenPom Paid API client (`kenpom_api.py`) normalization, CSV write & archive sync
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from betting_analyst.kenpom_api import (
    backfill_kenpom_archive,
    normalize_kenpom_ratings_rows,
    sync_kenpom_api,
)
from betting_analyst.pregame_intel import build_auto_game_override


class TestPregameLiveFeeds(unittest.TestCase):
    def test_nhl_confirmed_backup_overrides_rested_starter_and_checks_opponent(self) -> None:
        intel = {
            "sport": "NHL",
            "nhl_goalies": {
                "NYR": {
                    "starter": {"name": "Igor Shesterkin", "gsax_pg": 0.25},
                    "backup": {"name": "Jonathan Quick", "gsax_pg": -0.08},
                    "all_goalies": {
                        "igorshesterkin": {"name": "Igor Shesterkin", "gsax_pg": 0.25},
                        "jonathanquick": {"name": "Jonathan Quick", "gsax_pg": -0.08},
                    },
                    "baseline_starter_gsax": 0.25,
                },
                "NJD": {
                    "starter": {"name": "Jacob Markstrom", "gsax_pg": 0.12},
                    "backup": {"name": "Jake Allen", "gsax_pg": -0.05},
                    "all_goalies": {
                        "jacobmarkstrom": {"name": "Jacob Markstrom", "gsax_pg": 0.12},
                        "jakeallen": {"name": "Jake Allen", "gsax_pg": -0.05},
                    },
                    "baseline_starter_gsax": 0.12,
                },
            },
            "nhl_confirmed_starters": {
                # Rested NYR confirms backup Jonathan Quick against NJD!
                "NYR": {
                    "goalie": "Jonathan Quick",
                    "norm_name": "jonathanquick",
                    "status": "Confirmed",
                    "prob": 0.98,
                    "opponent": "NJD",
                },
            },
        }
        # Matchup matches opponent NJD -> backup delta (~ -0.323 GSAx) raises NJD expected goals!
        ov = build_auto_game_override("NHL", "NJD", "NYR", home_rest=3.0, away_rest=3.0, intel=intel)
        self.assertGreater(ov.get("away_score_adj_pts", 0.0), 0.28)
        self.assertIn("Jonathan Quick (Confirmed)", ov.get("notes", ""))
        self.assertAlmostEqual(ov["home_goalie_mixture"]["starter_gsax"], -0.08, places=3)
        self.assertAlmostEqual(ov["home_goalie_mixture"]["backup_prob"], 0.02, places=3)

        # Different opponent (BOS) must NOT inherit NJD's confirmed backup!
        ov_other = build_auto_game_override("NHL", "BOS", "NYR", home_rest=3.0, away_rest=3.0, intel=intel)
        self.assertNotIn("away_score_adj_pts", ov_other)
        self.assertIn("Igor Shesterkin", ov_other.get("notes", ""))

    def test_ncaaf_outdoor_wind_and_rain_applies_symmetric_total_drag_while_dome_is_zero(self) -> None:
        intel = {
            "sport": "NCAAF",
            "ncaaf_weather": {
                "IOWA@TENN": {
                    "is_dome": 0,
                    "wind_mph": 23.0,
                    "temp_f": 22.0,
                    "precip_mm": 2.0,
                    "source": "open_meteo",
                    "note": "Weather: 23mph wind, 22F, 2.0mm precip",
                },
                "TEX@UGA": {
                    "is_dome": 1,
                    "wind_mph": 0.0,
                    "temp_f": 70.0,
                    "precip_mm": 0.0,
                    "source": "dome",
                    "note": "Dome (Mercedes-Benz Stadium)",
                },
            },
            "ncaaf_injuries": {"IOWA": "QB Cade McNamara (Out)"},
        }
        ov_wind = build_auto_game_override("NCAAF", "IOWA", "TENN", intel=intel)
        self.assertEqual(ov_wind["is_dome"], 0)
        self.assertLess(ov_wind["home_score_adj_pts"], -2.0)
        self.assertEqual(ov_wind["home_score_adj_pts"], ov_wind["away_score_adj_pts"])
        self.assertIn("23mph wind", ov_wind["notes"])
        self.assertIn("QB Cade McNamara (Out)", ov_wind["notes"])

        ov_dome = build_auto_game_override("NCAAF", "TEX", "UGA", intel=intel)
        self.assertEqual(ov_dome["is_dome"], 1)
        self.assertNotIn("home_score_adj_pts", ov_dome)
        self.assertIn("Dome", ov_dome["notes"])

    def test_kenpom_api_normalization_sync_and_missing_key_graceful_skip(self) -> None:
        # 1. Missing key degrades gracefully without raising
        with mock.patch.dict("os.environ", {"KENPOM_API_KEY": ""}, clear=False):
            skipped = sync_kenpom_api(api_key="")
            self.assertFalse(skipped["ok"])
            self.assertTrue(skipped["skipped"])

        # 2. Normalization + atomic live CSV & dated snapshot write with mocked 320-team payload
        fake_payload = [
            {
                "RankAdjEM": i + 1,
                "TeamName": f"Team {i + 1}",
                "ConfShort": "SEC",
                "AdjOE": 120.0 - i * 0.05,
                "AdjDE": 92.0 + i * 0.05,
                "AdjTempo": 68.5,
                "Luck": 0.01,
                "SOS": 5.0,
                "Pythag": 0.85,
            }
            for i in range(320)
        ]
        norm = normalize_kenpom_ratings_rows(fake_payload)
        self.assertEqual(len(norm), 320)
        self.assertAlmostEqual(float(norm[0]["AdjEM"]), 28.0, places=3)

        with tempfile.TemporaryDirectory() as td:
            live_csv = Path(td) / "kenpom_ratings.csv"
            snap_dir = Path(td) / "kenpom_snapshots"
            with mock.patch("betting_analyst.kenpom_api._request_kenpom_endpoint", return_value=fake_payload):
                res = sync_kenpom_api(
                    api_key="test_dummy_key_only",
                    live_csv_path=live_csv,
                    snapshots_dir=snap_dir,
                    season=2027,
                    include_advanced=False,
                )
                self.assertTrue(res["ok"])
                self.assertEqual(res["teams"], 320)
                self.assertTrue(live_csv.exists())
                self.assertTrue(Path(res["snapshot_csv"]).exists())

                arc = backfill_kenpom_archive(
                    dates=["2026-12-01"],
                    api_key="test_dummy_key_only",
                    snapshots_dir=snap_dir,
                    pause_s=0.0,
                )
                self.assertTrue(arc["ok"])
                self.assertEqual(arc["fetched"], 1)
                self.assertTrue((snap_dir / "kenpom_pit_2026-12-01.csv").exists())

    def test_ncaaf_bowl_optout_parser_and_override_swing(self) -> None:
        from betting_analyst.pregame_intel import _parse_covers_bowl_optouts_html

        sample_html = """
        <h3><img src="https://img.covers.com/covers/data/svg_logos/ncaaf/m-oh.svg">Miami (OH) opt-outs, injuries &amp; transfers</h3>
        <div><table>
          <thead><tr><th>Player/coach</th><th>Status</th><th>Snaps</th><th>Notes</th></tr></thead>
          <tbody>
            <tr><td>Malcolm McCain, LB</td><td>Transfer portal</td><td>752</td><td>99 tackles</td></tr>
            <tr><td>Kris Manu, IOL</td><td>Transfer portal</td><td>719</td><td>0 sacks allowed</td></tr>
            <tr><td>Roosevelt Andrews, DT</td><td>Transfer portal</td><td>610</td><td>7.5 sacks</td></tr>
            <tr><td>Braylon Isom, WR</td><td>Transfer portal</td><td>540</td><td>512 yds</td></tr>
            <tr><td>Old Injury Guy, CB</td><td>Injured</td><td>210</td><td>Hasn't played since Week 5</td></tr>
          </tbody>
        </table></div>
        <h3><img src="https://img.covers.com/covers/data/svg_logos/ncaaf/tol.svg">Cure Bowl TV: ESPN Toledo opt-outs, injuries &amp; transfers</h3>
        <div><table>
          <thead><tr><th>Player/coach</th><th>Status</th><th>Snaps</th><th>Notes</th></tr></thead>
          <tbody>
            <tr><td>John Alan Richter, QB</td><td>Transfer portal</td><td>888</td><td>3,153 yds, 23 TDs</td></tr>
            <tr><td>Cris Reisert, OC</td><td>Hired by Georgia Tech (OC)</td><td>N/A</td><td>Interim</td></tr>
          </tbody>
        </table></div>
        """
        parsed = _parse_covers_bowl_optouts_html(sample_html, known_teams={"M-OH", "DEL", "TOL", "GASO"})
        self.assertIn("M-OH", parsed)
        self.assertIn("TOL", parsed)
        # Week-5 injury must be ignored (0 freshness); only 4 fresh portal losses counted for M-OH
        self.assertEqual(parsed["M-OH"]["n_absences"], 4)
        self.assertGreater(parsed["M-OH"]["net_loss_pts"], 3.5)
        self.assertTrue(parsed["TOL"]["qb_out"])
        self.assertGreater(parsed["TOL"]["net_loss_pts"], 5.5)

        ov = build_auto_game_override("NCAAF", "DEL", "M-OH", intel={"sport": "NCAAF", "ncaaf_bowl_optouts": parsed})
        # Miami (OH) home offense drops, Delaware away offense rises against depleted M-OH defense
        self.assertLess(ov["home_score_adj_pts"], -1.5)
        self.assertGreater(ov["away_score_adj_pts"], 1.5)
        self.assertTrue(ov["has_bowl_optouts"])
        self.assertIn("Malcolm McCain", ov["notes"])


if __name__ == "__main__":
    unittest.main()
