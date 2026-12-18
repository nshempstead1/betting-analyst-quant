"""Closing-line join used only for benchmarking: conventions, sign orientation, no network."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from research.r2.market_join import american_to_prob, attach_market, devig_home, pick_close


def _book(name, spread, total, ml_h, ml_a):
    snap = {"spread": spread, "total": total, "ml_home": ml_h, "ml_away": ml_a}
    return {"book": name, "close": snap, "open": snap}


class ConventionTests(unittest.TestCase):
    def test_american_to_prob_and_devig(self) -> None:
        self.assertAlmostEqual(american_to_prob(-200), 2 / 3, places=6)
        self.assertAlmostEqual(american_to_prob(150), 0.4, places=6)
        self.assertIsNone(american_to_prob(0))
        p = devig_home(-200, 170)  # implied 0.6667 + 0.3704 -> normalised
        self.assertAlmostEqual(p, (2 / 3) / (2 / 3 + 100 / 270), places=6)
        self.assertGreater(p, 0.5)
        self.assertIsNone(devig_home(None, 100))

    def test_book_priority_and_incomplete_rows(self) -> None:
        books = [_book("Other", -3.0, 200.5, -150, 130), _book("Draft Kings", -4.5, 201.5, -180, 150), {"book": "ESPN BET", "close": {"spread": -4.0}}]
        pc = pick_close(books)
        self.assertEqual((pc["market_book"], pc["market_total"], pc["market_spread_home_raw"], pc["market_source"]), ("Draft Kings", 201.5, -4.5, "close"))

    def test_junk_close_falls_back_to_top_level_and_junk_everywhere_is_rejected(self) -> None:
        junk = {"spread": -110.0, "total": -110.0, "ml_home": -150, "ml_away": 130}      # prices stored in the line fields
        top = {"book": "ESPN BET", "spread": -3.0, "total": 216.5, "ml_home": -150, "ml_away": 130, "close": junk}
        pc = pick_close([top])
        self.assertEqual((pc["market_source"], pc["market_total"], pc["market_spread_home_raw"]), ("top", 216.5, -3.0))
        nulls = {"book": "X", "spread": -3.0, "total": 216.5, "ml_home": -150, "ml_away": 130, "close": {k: None for k in ("spread", "total", "ml_home", "ml_away")}}
        self.assertEqual(pick_close([nulls])["market_source"], "top")
        bad_top = {"book": "Y", "spread": -110.0, "total": -110.0, "ml_home": -150, "ml_away": 130, "close": junk}
        self.assertIsNone(pick_close([bad_top]))
        self.assertEqual(pick_close([bad_top, top])["market_book"], "ESPN BET")  # a good book wins over a junk one
        self.assertIsNone(pick_close([{"book": "x", "close": {"total": 200}}]))
        self.assertIsNone(pick_close([]))


class AttachTests(unittest.TestCase):
    def _games(self, n=300, seed=1):
        rng = np.random.default_rng(seed)
        margin = rng.normal(0, 12, n).round()
        return pd.DataFrame({"game_id": np.arange(1, n + 1), "margin_home": margin, "home_win": (margin > 0).astype(int), "total_points": rng.normal(220, 15, n).round()}), margin

    def _write(self, td, games, margin, flip=False):
        lines = []
        for gid, m in zip(games["game_id"], margin):
            true_home_line = -(m * 0.4)                # favourite (home wins) -> negative home handicap
            raw = -true_home_line if flip else true_home_line
            ml_h, ml_a = (-180, 150) if m > 0 else (150, -180)
            lines.append(json.dumps({"game_id": str(gid), "espn_id": str(gid), "odds": [_book("Draft Kings", float(raw), 220.5, ml_h, ml_a)]}))
        lines.append(json.dumps({"game_id": "9999", "espn_id": "9999", "odds": []}))  # game with no usable line
        p = Path(td) / "nba.jsonl"
        p.write_text("\n".join(lines) + "\n")
        return p

    def test_spread_sign_is_oriented_from_the_data_not_assumed(self) -> None:
        games, margin = self._games()
        for flip in (False, True):
            with tempfile.TemporaryDirectory() as td:
                out, info = attach_market(games, self._write(td, games, margin, flip=flip))
            self.assertLess(info["spread_vs_margin_corr_after"], -0.5, flip)  # home handicap vs home margin: negative
            self.assertEqual(info["spread_sign_applied"], -1.0 if flip else 1.0)
            self.assertEqual(info["coverage_pct"], 100.0)
            self.assertIn("market_total", out.columns)
            self.assertNotIn("market_spread_home_raw", out.columns)

    def test_cover_target_matches_model_lab_convention(self) -> None:
        games, margin = self._games()
        with tempfile.TemporaryDirectory() as td:
            out, _ = attach_market(games, self._write(td, games, margin))
        # model_lab: home covers when margin_home + market_spread_home > 0
        covered = (out["margin_home"] + out["market_spread_home"] > 0)
        self.assertTrue(0.3 < covered.mean() < 0.7)

    def test_fair_prob_tracks_the_winner_and_missing_games_stay_nan(self) -> None:
        games, margin = self._games()
        extra = pd.DataFrame({"game_id": [9999], "margin_home": [3.0], "home_win": [1], "total_points": [210.0]})
        g2 = pd.concat([games, extra], ignore_index=True)
        with tempfile.TemporaryDirectory() as td:
            out, info = attach_market(g2, self._write(td, games, margin))
        self.assertTrue(out.loc[out["game_id"] == 9999, "market_fair_prob_home"].isna().all())
        self.assertLess(info["coverage_pct"], 100.0)
        self.assertGreater(info["fair_prob_vs_homewin_corr"], 0.5)
        self.assertEqual(len(out), len(g2))  # left join never drops or duplicates games

    def test_module_is_offline(self) -> None:
        src = Path(__file__).resolve().parents[1].joinpath("research", "r2", "market_join.py").read_text()
        for banned in ("requests", "urllib", "socket", "subprocess", "POLYMARKET"):
            self.assertNotIn(banned, src)


if __name__ == "__main__":
    unittest.main()
