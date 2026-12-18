import unittest
from pathlib import Path

import pandas as pd

from betting_analyst.pm_us_props import (
    compute_live_prop_injury_modifiers,
    load_nfl_prop_regimes,
    project_player_prop_prob,
)


class TestNFLPropsV4Upgrades(unittest.TestCase):
    def test_live_prop_injury_modifiers_defense_and_teammates(self) -> None:
        raw_inj = {
            "SF": [
                {"name": "Deommodore Lenoir", "pos": "CB", "miss_prob": 1.0, "status": "Out"},
                {"name": "Mike Evans", "pos": "WR", "miss_prob": 0.95, "status": "Out"},
            ],
            "LAC": [
                {"name": "Daiyan Henley", "pos": "LB", "miss_prob": 1.0, "status": "Out"},
                {"name": "Kimani Vidal", "pos": "RB", "miss_prob": 1.0, "status": "Out"},
            ],
        }
        df_players = pd.DataFrame(
            [
                {"season": 2026, "week": w, "team": "SF", "player_norm": "mike evans", "targets": 8.0, "carries": 0.0}
                for w in range(1, 7)
            ]
            + [
                {"season": 2026, "week": w, "team": "LAC", "player_norm": "kimani vidal", "targets": 2.0, "carries": 12.0}
                for w in range(1, 7)
            ]
        )

        # Kittle (SF TE) vs LAC (Henley LB OUT) + teammate Mike Evans WR OUT -> stacked boost, capped cleanly
        k_mult, k_notes = compute_live_prop_injury_modifiers(
            raw_inj, df_players,
            player_team="SF", opp_team="LAC", player_pos="TE",
            player_norm="george kittle", prop_type="REC_YDS",
        )
        self.assertGreater(k_mult, 1.08)
        self.assertLessEqual(k_mult, 1.14)
        self.assertTrue(any("Henley" in n for n in k_notes))
        self.assertTrue(any("Evans" in n for n in k_notes))

        # McConkey (LAC WR) vs SF (Lenoir CB OUT) -> WR receiving boost
        m_mult, m_notes = compute_live_prop_injury_modifiers(
            raw_inj, df_players,
            player_team="LAC", opp_team="SF", player_pos="WR",
            player_norm="ladd mcconkey", prop_type="REC_YDS",
        )
        self.assertGreater(m_mult, 1.03)
        self.assertTrue(any("Lenoir" in n for n in m_notes))

        # Herbert (LAC QB) RUSH_YDS with RB Vidal OUT -> mild scramble boost
        h_mult, h_notes = compute_live_prop_injury_modifiers(
            raw_inj, df_players,
            player_team="LAC", opp_team="SF", player_pos="QB",
            player_norm="justin herbert", prop_type="RUSH_YDS",
        )
        self.assertGreater(h_mult, 1.02)
        self.assertTrue(any("Vidal" in n for n in h_notes))

        # INT prop is unaffected by offensive/defensive volume boosts
        int_mult, int_notes = compute_live_prop_injury_modifiers(
            raw_inj, df_players,
            player_team="LAC", opp_team="SF", player_pos="QB",
            player_norm="justin herbert", prop_type="INT",
        )
        self.assertEqual(int_mult, 1.0)
        self.assertEqual(int_notes, [])

    def test_right_skew_trap_and_regime_shift_acceleration(self) -> None:
        # Backup RB game log modeled on Kaelon Black's boom/bust profile
        df_skew = pd.DataFrame(
            {
                "season": [2026] * 8,
                "week": list(range(1, 9)),
                "rushing_yards": [8.0, 12.0, 6.0, 8.0, 25.0, 53.0, 70.0, 54.0],
                "carries": [3.0, 4.0, 3.0, 4.0, 7.0, 9.0, 11.0, 6.0],
                "targets": [0.0] * 8,
            }
        )
        res = project_player_prop_prob(
            df_skew, "rushing_yards", "yardage", line=30.0,
            proj_cfg={"recent_decay": 0.86, "yardage_cv_floor": 0.52, "yardage_cv_cap": 0.98},
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertGreater(res["proj_mean"], res["proj_median"])
        self.assertGreaterEqual(res["skew_ratio"], 1.14)
        mid_line = 0.5 * (res["proj_mean"] + res["proj_median"])
        res_trap = project_player_prop_prob(
            df_skew, "rushing_yards", "yardage", line=mid_line,
            proj_cfg={"recent_decay": 0.86, "yardage_cv_floor": 0.52, "yardage_cv_cap": 0.98},
        )
        assert res_trap is not None
        self.assertTrue(res_trap["right_skew_trap"])

        # Regime-shift override accelerates recency weighting toward recent OC/role jump
        df_shift = pd.DataFrame(
            {
                "season": [2026] * 9,
                "week": list(range(1, 10)),
                "receiving_yards": [20.0, 22.0, 18.0, 24.0, 19.0, 21.0, 78.0, 85.0, 92.0],
                "targets": [3.0, 3.0, 3.0, 4.0, 3.0, 3.0, 8.0, 9.0, 9.0],
                "carries": [0.0] * 9,
            }
        )
        res_base = project_player_prop_prob(
            df_shift, "receiving_yards", "yardage", line=50.0,
            proj_cfg={"recent_decay": 0.86, "regime_shift_enabled": False},
        )
        res_reg = project_player_prop_prob(
            df_shift, "receiving_yards", "yardage", line=50.0,
            proj_cfg={"recent_decay": 0.86, "regime_shift_enabled": True, "regime_shift_z_threshold": 1.15, "regime_shift_decay": 0.58},
        )
        assert res_base is not None and res_reg is not None
        self.assertTrue(res_reg["regime_shifted"])
        self.assertGreater(res_reg["proj_mean"], res_base["proj_mean"])
        self.assertGreater(res_reg["prob_yes"], res_base["prob_yes"])

    def test_load_nfl_prop_regimes_override(self) -> None:
        regs = load_nfl_prop_regimes(Path("configs/overrides/nfl_prop_regimes.json"))
        self.assertIn("LAC", regs)
        self.assertLess(float(regs["LAC"]["recent_decay"]), 0.70)

    def test_default_props_config_is_v4_and_monotonic_ladder(self) -> None:
        from betting_analyst.pm_us_props import DEFAULT_PROPS_CONFIG, enforce_monotonic_prop_ladder

        # P0-8: Single active NFL props config (v4)
        self.assertEqual(DEFAULT_PROPS_CONFIG.name, "nfl_props_v4.json")

        # P0-7: Probability curve is strictly non-increasing across yardage thresholds
        df_rb = pd.DataFrame(
            {
                "season": [2026] * 6,
                "week": list(range(1, 7)),
                "rushing_yards": [55.0, 72.0, 48.0, 81.0, 64.0, 70.0],
                "carries": [14.0, 17.0, 12.0, 19.0, 15.0, 16.0],
                "targets": [2.0] * 6,
            }
        )
        probs = []
        for ln in (30.0, 40.0, 50.0, 60.0, 70.0, 80.0):
            r = project_player_prop_prob(df_rb, "rushing_yards", "yardage", line=ln)
            self.assertIsNotNone(r)
            assert r is not None
            probs.append(float(r["prob_yes"]))
        for hi, lo in zip(probs, probs[1:]):
            self.assertGreaterEqual(hi, lo)

        # P0-7: enforce_monotonic_prop_ladder supersedes stale older rungs (>30m) and clamps inversions
        stale_and_inverted = [
            {
                "status": "PENDING",
                "sport": "NFL_PROPS",
                "event_slug": "nfl-gb-chi-2026-12-20",
                "player_norm": "emanuel wilson",
                "market_type": "RUSH_YDS",
                "line": 50.0,
                "side": "YES",
                "snapshot_utc": "2026-12-17T14:51:00Z",
                "raw_model_prob": 0.628,
                "blended_prob": 0.628,
                "maker_bid_price": 0.50,
                "price_paid": 0.52,
            },
            {
                "status": "PENDING",
                "sport": "NFL_PROPS",
                "event_slug": "nfl-gb-chi-2026-12-20",
                "player_norm": "emanuel wilson",
                "market_type": "RUSH_YDS",
                "line": 60.0,
                "side": "YES",
                "snapshot_utc": "2026-12-17T23:35:00Z",
                "raw_model_prob": 0.680,
                "blended_prob": 0.680,
                "maker_bid_price": 0.50,
                "price_paid": 0.52,
            },
            # Same-snapshot inverted rungs on another player should be clamped monotonically
            {
                "status": "PENDING",
                "sport": "NFL_PROPS",
                "event_slug": "nfl-sea-phi-2026-12-20",
                "player_norm": "saquon barkley",
                "market_type": "RUSH_YDS",
                "line": 50.0,
                "side": "YES",
                "snapshot_utc": "2026-12-18T12:00:00Z",
                "raw_model_prob": 0.610,
                "blended_prob": 0.610,
                "maker_bid_price": 0.50,
                "price_paid": 0.52,
            },
            {
                "status": "PENDING",
                "sport": "NFL_PROPS",
                "event_slug": "nfl-sea-phi-2026-12-20",
                "player_norm": "saquon barkley",
                "market_type": "RUSH_YDS",
                "line": 60.0,
                "side": "YES",
                "snapshot_utc": "2026-12-18T12:05:00Z",
                "raw_model_prob": 0.650,
                "blended_prob": 0.650,
                "maker_bid_price": 0.50,
                "price_paid": 0.52,
            },
        ]
        cleaned = enforce_monotonic_prop_ladder(stale_and_inverted)
        ew_rows = [r for r in cleaned if r["player_norm"] == "emanuel wilson"]
        self.assertEqual(len(ew_rows), 1)
        self.assertEqual(ew_rows[0]["line"], 60.0)

        sb_rows = sorted(
            [r for r in cleaned if r["player_norm"] == "saquon barkley"],
            key=lambda x: x["line"],
        )
        self.assertEqual(len(sb_rows), 2)
        self.assertGreaterEqual(sb_rows[0]["raw_model_prob"], sb_rows[1]["raw_model_prob"])


if __name__ == "__main__":
    unittest.main()
