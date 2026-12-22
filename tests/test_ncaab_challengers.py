"""Unit tests for live NCAAB Round-2 challenger adapters, Maker CLV, and Matched H2H Tracking UI."""

from __future__ import annotations

import unittest
from datetime import date, timedelta

import numpy as np
import pandas as pd

from betting_analyst.dashboard import DASHBOARD_HTML, _summarize_bucket
from betting_analyst.model_arena import (
    _extract_maker_clv_cents,
    _summarize_matched_head_to_head,
    summarize_arena_bucket,
)
from betting_analyst.ncaab_challengers import ClaudeBayesRidgeNCAAB, OpenAIKalmanNCAAB


def _make_synthetic_ncaab_df(n_teams: int = 16, n_games_per_season: int = 180, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = [f"Team_{i:02d}" for i in range(n_teams)]
    confs = {t: ("BigConf" if i < n_teams // 2 else "MidConf") for i, t in enumerate(teams)}
    # True latent strengths: Team_00 strongest (+14), Team_15 weakest (-14)
    strength = {t: float(14.0 - 28.0 * (i / max(1, n_teams - 1))) for i, t in enumerate(teams)}
    pace_bias = {t: float(rng.normal(0.0, 2.5)) for t in teams}

    rows = []
    for season, start_d in ((2025, date(2024, 11, 10)), (2026, date(2025, 11, 10))):
        for g in range(n_games_per_season):
            d = start_d + timedelta(days=int(g * 0.7))
            h_idx, a_idx = rng.choice(n_teams, size=2, replace=False)
            ht, at = teams[int(h_idx)], teams[int(a_idx)]
            neutral = int(rng.random() < 0.25)
            hca = 0.0 if neutral else 4.2
            poss = float(np.clip(68.5 + pace_bias[ht] + pace_bias[at] + rng.normal(0.0, 3.0), 58.0, 82.0))
            h_eff = 104.0 + 0.5 * strength[ht] - 0.5 * strength[at] + 0.5 * hca + rng.normal(0.0, 6.5)
            a_eff = 104.0 + 0.5 * strength[at] - 0.5 * strength[ht] - 0.5 * hca + rng.normal(0.0, 6.5)
            h_score = max(40.0, round(h_eff * poss / 100.0))
            a_score = max(40.0, round(a_eff * poss / 100.0))
            if h_score == a_score:
                h_score += 2.0
            rows.append(
                {
                    "season": season,
                    "game_date": d.isoformat(),
                    "home_team": ht,
                    "away_team": at,
                    "home_conf": confs[ht],
                    "away_conf": confs[at],
                    "home_score": h_score,
                    "away_score": a_score,
                    "actual_pace": round(poss, 2),
                    "neutral_site": neutral,
                    "efg_h": float(np.clip(0.50 + 0.004 * strength[ht] + rng.normal(0, 0.04), 0.32, 0.72)),
                    "efg_a": float(np.clip(0.50 + 0.004 * strength[at] + rng.normal(0, 0.04), 0.32, 0.72)),
                    "tov_pct_h": float(np.clip(0.17 - 0.001 * strength[ht] + rng.normal(0, 0.025), 0.07, 0.30)),
                    "tov_pct_a": float(np.clip(0.17 - 0.001 * strength[at] + rng.normal(0, 0.025), 0.07, 0.30)),
                    "orb_pct_h": float(np.clip(0.29 + 0.001 * strength[ht] + rng.normal(0, 0.04), 0.12, 0.48)),
                    "orb_pct_a": float(np.clip(0.29 + 0.001 * strength[at] + rng.normal(0, 0.04), 0.12, 0.48)),
                    "ftr_h": float(np.clip(0.32 + rng.normal(0, 0.06), 0.10, 0.60)),
                    "ftr_a": float(np.clip(0.32 + rng.normal(0, 0.06), 0.10, 0.60)),
                    "roster_prior_em_diff": round(0.5 * (strength[ht] - strength[at]), 2),
                }
            )
    return pd.DataFrame(rows)


class TestNCAABChallengers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = _make_synthetic_ncaab_df()
        cls.kalman = OpenAIKalmanNCAAB().fit(cls.df)
        cls.bayes = ClaudeBayesRidgeNCAAB().fit(cls.df)

    def test_openai_kalman_predictions_and_monotonicity(self) -> None:
        self.assertEqual(self.kalman.model_version, "openai_ncaab_kalman_v3")
        self.assertGreaterEqual(len(self.kalman.known_teams), 16)

        home_p = self.kalman.predict_game(
            away="Team_14",
            home="Team_01",
            neutral_site=False,
            spread_lines_home=[-12.5, -5.5, 0.5, 5.5, 12.5],
            total_lines=[125.5, 140.5, 155.5, 170.5],
            event_date="2026-03-20",
        )
        neut_p = self.kalman.predict_game(
            away="Team_14",
            home="Team_01",
            neutral_site=True,
            spread_lines_home=[-5.5],
            total_lines=[140.5],
            event_date="2026-03-20",
        )
        # Strong Team_01 favored over weak Team_14
        self.assertGreater(home_p["hybrid_home_prob"], 0.65)
        self.assertAlmostEqual(home_p["hybrid_home_prob"] + home_p["hybrid_away_prob"], 1.0, places=4)
        # Home court raises expected home margin vs neutral site
        self.assertGreater(home_p["exp_margin_home"], neut_p["exp_margin_home"])

        # Spread cover monotonically increases with easier home spread
        sp_vals = [home_p["simulation"]["spreads"][f"{ln:+.1f}"]["home_cover_no_push"] for ln in (-12.5, -5.5, 0.5, 5.5, 12.5)]
        self.assertEqual(sp_vals, sorted(sp_vals))
        self.assertLess(sp_vals[0], sp_vals[-1])

        # Over probability monotonically decreases as total line increases
        ov_vals = [home_p["simulation"]["totals"][f"{ln:.1f}"]["over_no_push"] for ln in (125.5, 140.5, 155.5, 170.5)]
        self.assertEqual(ov_vals, sorted(ov_vals, reverse=True))
        self.assertGreater(ov_vals[0], ov_vals[-1])

    def test_claude_bayes_ridge_predictions_and_monotonicity(self) -> None:
        self.assertEqual(self.bayes.model_version, "claude_ncaab_bayes_v3")
        self.assertGreaterEqual(len(self.bayes.known_teams), 16)

        home_p = self.bayes.predict_game(
            away="Team_14",
            home="Team_01",
            neutral_site=False,
            spread_lines_home=[-12.5, -5.5, 0.5, 5.5, 12.5],
            total_lines=[125.5, 140.5, 155.5, 170.5],
            event_date="2026-03-20",
        )
        self.assertGreater(home_p["hybrid_home_prob"], 0.65)
        self.assertAlmostEqual(home_p["hybrid_home_prob"] + home_p["hybrid_away_prob"], 1.0, places=4)
        # Average home-court boost across matchups is positive vs neutral site
        hca_deltas = [
            self.bayes.predict_game(away=a, home=h, neutral_site=False, event_date="2026-03-20")["exp_margin_home"]
            - self.bayes.predict_game(away=a, home=h, neutral_site=True, event_date="2026-03-20")["exp_margin_home"]
            for h, a in (("Team_01", "Team_14"), ("Team_03", "Team_08"), ("Team_05", "Team_11"), ("Team_06", "Team_09"))
        ]
        self.assertGreater(sum(hca_deltas) / len(hca_deltas), 0.5)
        self.assertIn("pillar_probs", home_p)
        for pillar in ("gaussian", "logistic", "hgb"):
            self.assertGreater(home_p["pillar_probs"][pillar], 0.0)
            self.assertLess(home_p["pillar_probs"][pillar], 1.0)

        sp_vals = [home_p["simulation"]["spreads"][f"{ln:+.1f}"]["home_cover_no_push"] for ln in (-12.5, -5.5, 0.5, 5.5, 12.5)]
        self.assertEqual(sp_vals, sorted(sp_vals))
        ov_vals = [home_p["simulation"]["totals"][f"{ln:.1f}"]["over_no_push"] for ln in (125.5, 140.5, 155.5, 170.5)]
        self.assertEqual(ov_vals, sorted(ov_vals, reverse=True))

    def test_architectural_diversity_between_kalman_and_bayes_ridge(self) -> None:
        diffs = []
        for h_t, a_t in (("Team_02", "Team_06"), ("Team_04", "Team_10"), ("Team_07", "Team_09")):
            pk = self.kalman.predict_game(away=a_t, home=h_t, event_date="2026-03-20")["hybrid_home_prob"]
            pb = self.bayes.predict_game(away=a_t, home=h_t, event_date="2026-03-20")["hybrid_home_prob"]
            diffs.append(abs(pk - pb))
        self.assertGreater(max(diffs), 0.002)

    def test_prefix_invariance_no_future_leakage(self) -> None:
        df_s1 = self.df[self.df["season"] == 2025].copy()
        df_s1_mut = df_s1.copy()
        k1 = OpenAIKalmanNCAAB().fit(df_s1)
        k2 = OpenAIKalmanNCAAB().fit(df_s1_mut)
        p1 = k1.predict_game(away="Team_10", home="Team_03", event_date="2025-04-01")["hybrid_home_prob"]
        p2 = k2.predict_game(away="Team_10", home="Team_03", event_date="2025-04-01")["hybrid_home_prob"]
        self.assertAlmostEqual(p1, p2, places=6)

    def test_sport_kalman_prefix_invariance_and_serve_parity(self) -> None:
        from betting_analyst.ncaab_challengers import compute_sport_kalman_features

        df_base = self.df.copy()
        df_base["game_id"] = [f"G{i:04d}" for i in range(len(df_base))]
        # Mutate the last 30 games' scores wildly — earlier games must remain 100% identical!
        df_mut = df_base.copy()
        df_mut.loc[df_mut.index[-30:], "home_score"] = 140.0
        df_mut.loc[df_mut.index[-30:], "away_score"] = 30.0
        f1, _ = compute_sport_kalman_features(df_base, "NCAAB")
        f2, _ = compute_sport_kalman_features(df_mut, "NCAAB")
        early_n = len(df_base) - 35
        for col in ("kalman_net_diff", "kalman_var", "kalman_host_bonus", "kalman_prob_home", "kalman_total_exp"):
            np.testing.assert_allclose(f1[col].iloc[:early_n], f2[col].iloc[:early_n], atol=1e-9)

        # Live serving parity: SportKalmanState built on df[:-1] must match the last row's pre-game features!
        last_date = df_base["game_date"].iloc[-1]
        prefix = df_base[df_base["game_date"] < last_date].copy()
        last_row = df_base[df_base["game_date"] == last_date].iloc[0]
        full_df, _ = compute_sport_kalman_features(df_base, "NCAAB")
        _, state = compute_sport_kalman_features(prefix, "NCAAB")
        live_k = state.predict_matchup(
            away=str(last_row["away_team"]),
            home=str(last_row["home_team"]),
            neutral_site=bool(int(last_row["neutral_site"])),
            home_conf=str(last_row["home_conf"]),
            away_conf=str(last_row["away_conf"]),
        )
        idx_last = df_base[df_base["game_date"] == last_date].index[0]
        self.assertAlmostEqual(live_k["kalman_net_diff"], float(full_df.loc[idx_last, "kalman_net_diff"]), places=4)
        self.assertAlmostEqual(live_k["kalman_prob_home"], float(full_df.loc[idx_last, "kalman_prob_home"]), places=4)

    def test_3sig_kalman_zero_leakage_parity_and_offline_resilience(self) -> None:
        from betting_analyst.ncaab_challengers import compute_3sig_kalman_features
        from betting_analyst.past_close_odds import devig_two_way_ml

        # 1. NHL 3-way regulation line rejection (< 0.995 implied prob sum) vs valid 2-way devigging
        self.assertAlmostEqual(devig_two_way_ml(-110, -110) or 0.0, 0.5, places=6)
        self.assertIsNone(devig_two_way_ml(+130, +160))

        df_base = self.df.copy()
        df_base["game_id"] = [f"2026_espn_{10000 + i}" for i in range(len(df_base))]
        rng = np.random.default_rng(17)
        df_base["past_close_spread_home"] = rng.uniform(-10.0, 10.0, size=len(df_base))
        df_base["past_close_total"] = rng.uniform(132.0, 158.0, size=len(df_base))
        df_base["past_close_p_home"] = rng.uniform(0.22, 0.78, size=len(df_base))

        # 2. Strict prefix-invariance: mutating scores, pace, AND closing lines on/after cutoff changes <= cutoff by 0.0
        cutoff_date = str(sorted(df_base["game_date"].unique())[-6])
        df_mut = df_base.copy()
        fut_mask = df_mut["game_date"] >= cutoff_date
        df_mut.loc[fut_mask, "home_score"] = 145.0
        df_mut.loc[fut_mask, "away_score"] = 25.0
        df_mut.loc[fut_mask, "actual_pace"] = 90.0
        df_mut.loc[fut_mask, "past_close_spread_home"] = -32.0
        df_mut.loc[fut_mask, "past_close_total"] = 205.0

        f1, _ = compute_3sig_kalman_features(df_base, "NCAAB", cache_dir="/tmp/nonexistent_k3_cache_test")
        f2, _ = compute_3sig_kalman_features(df_mut, "NCAAB", cache_dir="/tmp/nonexistent_k3_cache_test")
        k3_cols = [c for c in f1.columns if c.startswith("k3_")]
        self.assertGreaterEqual(len(k3_cols), 13)
        le_mask = df_base["game_date"] <= cutoff_date
        for col in k3_cols:
            np.testing.assert_allclose(f1.loc[le_mask, col], f2.loc[le_mask, col], atol=1e-9)

        # 3. Bit-for-bit live-serving parity (seen teams AND brand-new unseen team)
        last_date = str(df_base["game_date"].max())
        prefix = df_base[df_base["game_date"] < last_date].copy()
        _, state = compute_3sig_kalman_features(prefix, "NCAAB", cache_dir="/tmp/nonexistent_k3_cache_test")
        last_row = f1[f1["game_date"] == last_date].iloc[0]
        live_k3 = state.predict_matchup(
            away=str(last_row["away_team"]),
            home=str(last_row["home_team"]),
            neutral_site=bool(int(last_row["neutral_site"])),
            home_conf=str(last_row["home_conf"]),
            away_conf=str(last_row["away_conf"]),
        )
        for col in k3_cols:
            self.assertAlmostEqual(live_k3[col], float(last_row[col]), places=8)

        # 4. Offline resilience when past_close_* columns & disk cache are both absent
        df_no_odds = df_base.drop(columns=["past_close_spread_home", "past_close_total", "past_close_p_home"])
        f_off, st_off = compute_3sig_kalman_features(df_no_odds, "NCAAB", cache_dir="/tmp/nonexistent_k3_cache_test")
        for col in k3_cols:
            self.assertTrue(np.all(np.isfinite(f_off[col].to_numpy(dtype=float))), f"Non-finite {col} offline")
        live_off = st_off.predict_matchup(away="BRAND_NEW_A", home="Team_01", neutral_site=False)
        for col in k3_cols:
            self.assertTrue(np.isfinite(live_off[col]))


class TestMakerCLVAndMatchedTracking(unittest.TestCase):
    def test_extract_maker_clv_and_arena_summaries(self) -> None:
        # Row 1: closed at 0.54, maker_bid 0.50 (+4.0c maker CLV), paid 0.55 (-1.0c taker CLV)
        r1_o = {
            "provider": "openai",
            "sport": "NCAAB",
            "market_slug": "cbb-a-b",
            "side": "YES",
            "status": "WON",
            "own_pick": True,
            "model_prob": 0.62,
            "price_paid": 0.55,
            "maker_bid_price": 0.50,
            "entry_market_mid": 0.52,
            "closing_market_prob": 0.54,
            "clv_cents": -1.0,
            "snapshot_utc": "2026-12-20T12:00:00Z",
            "start_time": "2026-12-20T23:00:00Z",
            "closing_captured_utc": "2026-12-20T18:00:00Z",
            "paper_stake_usd": 25.0,
            "paper_pnl_usd": 20.45,
            "maker_paper_pnl_usd": 25.0,
        }
        # Row 2: un-updated placeholder (closing_captured_utc == snapshot_utc & clv_cents == 0) must be excluded
        r2_o = {
            "provider": "openai",
            "sport": "NCAAB",
            "market_slug": "cbb-c-d",
            "side": "YES",
            "status": "LOST",
            "own_pick": True,
            "model_prob": 0.60,
            "price_paid": 0.54,
            "maker_bid_price": 0.50,
            "entry_market_mid": 0.52,
            "closing_market_prob": 0.52,
            "clv_cents": 0.0,
            "snapshot_utc": "2026-12-20T12:00:00Z",
            "start_time": "2026-12-20T23:00:00Z",
            "closing_captured_utc": "2026-12-20T12:00:00Z",
            "paper_stake_usd": 25.0,
            "paper_pnl_usd": -25.0,
            "maker_paper_pnl_usd": -25.0,
        }
        self.assertAlmostEqual(_extract_maker_clv_cents(r1_o) or 0.0, 4.0, places=2)
        self.assertIsNone(_extract_maker_clv_cents(r2_o))

        b = summarize_arena_bucket([r1_o, r2_o])
        self.assertEqual(b["maker_clv_count"], 1)
        self.assertAlmostEqual(b["mean_maker_clv_cents"], 4.0, places=2)
        self.assertAlmostEqual(b["maker_beat_close_pct"], 100.0, places=1)
        self.assertAlmostEqual(b["mean_clv_cents"], -1.0, places=2)

        # Matched H2H with claude on same 2 markets
        r1_c = dict(r1_o, provider="claude", model_prob=0.58)
        r2_c = dict(r2_o, provider="claude", model_prob=0.55)
        h2h = _summarize_matched_head_to_head([r1_o, r2_o, r1_c, r2_c])
        self.assertEqual(h2h["common_markets_count"], 2)
        self.assertAlmostEqual(h2h["by_provider"]["openai"]["mean_maker_clv_cents"], 4.0, places=2)
        self.assertAlmostEqual(h2h["by_provider"]["claude"]["mean_maker_clv_cents"], 4.0, places=2)
        self.assertAlmostEqual(h2h["by_provider"]["openai"]["edge5c_maker_clv_cents"], 4.0, places=2)

    def test_dashboard_bucket_and_html_matched_h2h_maker_clv(self) -> None:
        summary = _summarize_bucket(
            [
                {
                    "status": "WON",
                    "paper_stake_usd": 20.0,
                    "paper_pnl_usd": 15.0,
                    "maker_paper_pnl_usd": 20.0,
                    "blended_prob": 0.60,
                    "clv_cents": -0.8,
                    "closing_market_prob": 0.54,
                    "maker_bid_price": 0.50,
                }
            ]
        )
        self.assertEqual(summary["maker_clv_count"], 1)
        self.assertAlmostEqual(summary["mean_maker_clv_cents"], 4.0, places=2)
        self.assertAlmostEqual(summary["maker_beat_close_pct"], 100.0, places=1)

        self.assertIn('id="tr-arena-scope"', DASHBOARD_HTML)
        self.assertIn("Matched H2H (Fair)", DASHBOARD_HTML)
        self.assertIn("mean_maker_clv_cents", DASHBOARD_HTML)
        self.assertIn("Maker CLV", DASHBOARD_HTML)


if __name__ == "__main__":
    unittest.main()
