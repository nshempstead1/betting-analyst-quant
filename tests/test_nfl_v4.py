"""Tests for the NFL v4 challenger models: market-power features, market-denoised training, per-market
blend weights, closing-market benchmark, simulator re-centring and the props calibration lab."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from betting_analyst.model_lab import (
    ConfigurableEnsemble,
    _market_benchmark,
    load_model_config,
    paired_bootstrap_delta,
)
from betting_analyst.pm_us_paper import DEFAULT_SPORT_CONFIGS, NFL_DIVISIONS, resolve_model_weight
from betting_analyst.pm_us_props import compute_population_prop_means, project_player_prop_prob
from betting_analyst.props_lab import summarize_props_eval
from betting_analyst.stage3_ingest import compute_nfl_market_power, project_nfl_market_power
from betting_analyst.stage5_sim import simulate_nfl_game


def _toy_games(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = ["AAA", "BBB", "CCC", "DDD"]
    strength = {"AAA": 6.0, "BBB": 2.0, "CCC": -2.0, "DDD": -6.0}
    rows = []
    for i in range(n):
        h, a = rng.choice(teams, size=2, replace=False)
        rows.append(
            {
                "game_id": f"g{i:03d}",
                "season": 2025 if i < n // 2 else 2026,
                "game_date": (pd.Timestamp("2025-09-01") + pd.Timedelta(days=7 * i)).strftime("%Y-%m-%d"),
                "home_team": h,
                "away_team": a,
                "neutral_site": 0,
                "market_spread_home": -(strength[h] - strength[a] + 2.0),
                "market_total": 44.0 + 0.3 * (strength[h] + strength[a]),
            }
        )
    return pd.DataFrame(rows)


class NflMarketPowerTests(unittest.TestCase):
    def test_market_power_is_leak_free_and_learns_strength(self) -> None:
        games = _toy_games()
        feats, state = compute_nfl_market_power(games)
        self.assertEqual(len(feats), len(games))

        # A game's own closing line must never influence its own pre-game feature...
        altered = games.copy()
        altered.loc[altered["game_id"] == "g030", "market_spread_home"] = 20.0
        feats_alt, _ = compute_nfl_market_power(altered)
        base = feats.set_index("game_id")
        alt = feats_alt.set_index("game_id")
        self.assertAlmostEqual(base.loc["g030", "mkt_power_margin_home"], alt.loc["g030", "mkt_power_margin_home"], places=6)
        self.assertTrue(np.allclose(base.loc[:"g030", "mkt_power_margin_home"], alt.loc[:"g030", "mkt_power_margin_home"]))
        # ...but it must move later games involving those teams
        self.assertFalse(np.allclose(base.loc["g031":, "mkt_power_margin_home"], alt.loc["g031":, "mkt_power_margin_home"]))

        # Ratings recover the latent ordering, and late-sample predictions track the closing line
        r = state["margin_ratings"]
        self.assertGreater(r["AAA"], r["BBB"])
        self.assertGreater(r["CCC"], r["DDD"])
        late = games.merge(feats, on="game_id").tail(20)
        self.assertLess(float(np.mean(np.abs(late["mkt_power_margin_home"] + late["market_spread_home"]))), 1.5)

        m_home, tot = project_nfl_market_power(state, "AAA", "DDD", neutral_site=False, season=2026)
        m_neutral, _ = project_nfl_market_power(state, "AAA", "DDD", neutral_site=True, season=2026)
        self.assertGreater(m_home, m_neutral)
        self.assertGreater(m_neutral, 5.0)
        self.assertTrue(35.0 < tot < 55.0)


class NflV4ConfigAndBlendTests(unittest.TestCase):
    def test_challenger_config_and_per_market_weights(self) -> None:
        # v4 is a challenger: it must coexist with the default config, never replace it
        cfg_path = Path("configs/models/nfl_v4.json")
        self.assertNotEqual(DEFAULT_SPORT_CONFIGS["NFL"].name, cfg_path.name)
        self.assertTrue(DEFAULT_SPORT_CONFIGS["NFL"].exists())
        cfg = load_model_config(cfg_path)
        self.assertEqual(cfg["model_version"], "nfl_v4")
        self.assertEqual(load_model_config("configs/models/nfl_props_v4.json")["model_version"], "nfl_props_v4")
        self.assertIn("mkt_power_margin_home", cfg["features"])
        self.assertGreater(float(cfg["ensemble"]["market_label_weight"]), 0.0)

        pt = cfg["paper_trading"]
        # Walk-forward evidence: small weight on sides, none on totals
        self.assertLessEqual(resolve_model_weight(pt, "ML"), 0.15)
        self.assertLessEqual(resolve_model_weight(pt, "SPREAD"), 0.15)
        self.assertEqual(resolve_model_weight(pt, "TOTAL"), 0.0)
        # Legacy single-weight configs keep working; unknown market types fall back to it
        self.assertEqual(resolve_model_weight({"market_blend_weight": 0.25}, "SPREAD"), 0.25)
        self.assertEqual(resolve_model_weight({"market_blend_weight": 0.25, "market_blend_weights": {"ML": 0.1}}, "TOTAL"), 0.25)
        self.assertEqual(resolve_model_weight({}, "ML", default=0.3), 0.3)

        self.assertEqual(len(NFL_DIVISIONS), 32)
        self.assertEqual(NFL_DIVISIONS["DAL"], NFL_DIVISIONS["NYG"])
        self.assertNotEqual(NFL_DIVISIONS["DAL"], NFL_DIVISIONS["KC"])

    def test_market_denoised_training_tracks_the_closing_line(self) -> None:
        rng = np.random.default_rng(3)
        n = 500
        signal = rng.normal(0.0, 5.0, n)
        spread_home = -(signal + rng.normal(0.0, 0.5, n))
        margin = signal + rng.normal(0.0, 13.0, n)
        total = 45.0 + rng.normal(0.0, 13.0, n)
        noise_cols = {f"noise_{i}": rng.normal(size=n) for i in range(12)}
        df = pd.DataFrame(
            {
                "game_id": [f"g{i}" for i in range(n)],
                "game_date": pd.date_range("2022-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
                "weak_a": signal + rng.normal(0.0, 6.0, n),
                "weak_b": signal + rng.normal(0.0, 6.0, n),
                "weak_c": signal + rng.normal(0.0, 6.0, n),
                **noise_cols,
                "ridge_margin_home": signal + rng.normal(0.0, 4.0, n),
                "ridge_total_exp": 45.0 + rng.normal(0.0, 2.0, n),
                "home_win": (margin > 0).astype(int),
                "margin_home": margin,
                "total_points": total,
                "market_spread_home": spread_home,
                "market_total": 45.0 + rng.normal(0.0, 1.0, n),
            }
        )
        df["elo_prob_home"] = 1.0 / (1.0 + np.exp(-df["weak_a"] / 8.0))
        df["market_fair_prob_home"] = 1.0 / (1.0 + np.exp(spread_home / 6.0))
        base_cfg = {
            "model_version": "toy",
            "sport": "NFL",
            "features": ["weak_a", "weak_b", "weak_c", "elo_prob_home", *noise_cols],
            "ensemble": {"xgb_n_estimators": 30, "score_blend": [0.0, 0.8, 0.2]},
        }
        tr, te = df.iloc[:250], df.iloc[250:]
        gaps = {}
        for lam in (0.0, 1.0):
            cfg = json.loads(json.dumps(base_cfg))
            cfg["ensemble"]["market_label_weight"] = lam
            ens = ConfigurableEnsemble(cfg).fit(tr)
            self.assertAlmostEqual(sum(ens.score_blend), 1.0, places=6)
            pred = ens.predict_frame(te)
            self.assertTrue(((pred["prob_ensemble"] > 0.0) & (pred["prob_ensemble"] < 1.0)).all())
            gaps[lam] = float(np.mean(np.abs(pred["pred_margin_home"] + te["market_spread_home"])))
        self.assertLess(gaps[1.0], 0.9 * gaps[0.0])

    def test_market_benchmark_gives_no_weight_to_an_uninformative_model(self) -> None:
        rng = np.random.default_rng(5)
        n = 3000
        mkt = rng.uniform(0.2, 0.8, n)
        y = (rng.random(n) < mkt).astype(int)
        spread = rng.normal(0.0, 5.0, n).round() + 0.5
        total_line = rng.normal(45.0, 4.0, n).round() + 0.5
        oos = pd.DataFrame(
            {
                "home_win": y,
                "market_fair_prob_home": mkt,
                "prob_final_hybrid": np.clip(mkt + rng.normal(0.0, 0.12, n), 0.03, 0.97),
                "market_spread_home": spread,
                "margin_home": -spread + rng.normal(0.0, 13.0, n),
                "prob_home_cover_close": rng.uniform(0.3, 0.7, n),
                "pred_margin_home": -spread + rng.normal(0.0, 2.0, n),
                "market_total": total_line,
                "total_points": total_line + rng.normal(0.0, 13.0, n),
                "prob_over_close": rng.uniform(0.3, 0.7, n),
                "pred_total": total_line + rng.normal(0.0, 2.0, n),
            }
        )
        mb = _market_benchmark(oos, {"paper_trading": {"market_blend_weight": 0.25}})
        self.assertEqual(set(mb), {"ML", "SPREAD", "TOTAL"})
        for key in mb:
            self.assertLessEqual(mb[key]["best_model_weight"], 0.1)
            self.assertGreater(mb[key]["model_log_loss"], mb[key]["market_log_loss"])
            # Betting the noise at the legacy 25% weight is worse than trusting the market
            self.assertGreater(mb[key]["log_loss_at_configured_weight"], mb[key]["log_loss_at_best_weight"])

    def test_paired_bootstrap_flags_real_and_null_differences(self) -> None:
        rng = np.random.default_rng(1)
        ids = [f"g{i}" for i in range(800)]
        a = pd.DataFrame({"game_id": ids, "log_loss": rng.normal(0.65, 0.3, 800)})
        better = a.assign(log_loss=a["log_loss"] - 0.05 + rng.normal(0.0, 0.05, 800))
        res = paired_bootstrap_delta(a, better, metric="log_loss", n_boot=500)
        self.assertGreater(res["ci_lo"], 0.0)
        same = a.assign(log_loss=a["log_loss"] + rng.normal(0.0, 0.05, 800))
        res0 = paired_bootstrap_delta(a, same, metric="log_loss", n_boot=500)
        self.assertTrue(res0["ci_lo"] < 0.0 < res0["ci_hi"])


class NflSimAndPropsTests(unittest.TestCase):
    def test_simulated_means_match_inputs(self) -> None:
        for mh, ma in ((12.0, 26.0), (22.0, 22.0), (30.0, 17.0)):
            sim = simulate_nfl_game(mh, ma, spread_lines_home=(), total_lines=(), n_sims=60_000, seed=9)
            self.assertLess(abs(sim["mean_home_score"] - mh), 0.45)
            self.assertLess(abs(sim["mean_away_score"] - ma), 0.45)
            self.assertLess(abs(sim["mean_total"] - (mh + ma)), 0.6)

    def test_props_long_run_baseline_and_count_prior_damp_hot_streaks(self) -> None:
        # 20 quiet games then a 4-game heater
        yards = [35.0, 42.0, 28.0, 50.0, 38.0] * 4 + [110.0, 95.0, 120.0, 105.0]
        tds = [0.0] * 20 + [1.0, 2.0, 1.0, 1.0]
        n = len(yards)
        pdf = pd.DataFrame(
            {
                "season": [2026] * n,
                "week": list(range(1, n + 1)),
                "receiving_yards": yards,
                "anytime_tds": tds,
                "targets": [7.0] * n,
                "carries": [0.0] * n,
            }
        )
        v2 = {"recent_decay": 0.78, "min_games_required": 4}
        v3 = {**v2, "long_run_weight": 0.5, "long_run_decay": 0.96, "mean_deflator": 0.96, "count_prior_games": 8}

        hot_v2 = project_player_prop_prob(pdf, "receiving_yards", "yardage", 80.0, proj_cfg=v2)
        hot_v3 = project_player_prop_prob(pdf, "receiving_yards", "yardage", 80.0, proj_cfg=v3)
        self.assertLess(hot_v3["proj_mean"], hot_v2["proj_mean"])
        self.assertLess(hot_v3["prob_yes"], hot_v2["prob_yes"])

        td_v2 = project_player_prop_prob(pdf, "anytime_tds", "count", 1.0, proj_cfg=v2, population_mean=0.3)
        td_v3 = project_player_prop_prob(pdf, "anytime_tds", "count", 1.0, proj_cfg=v3, population_mean=0.3)
        td_v3_no_prior = project_player_prop_prob(pdf, "anytime_tds", "count", 1.0, proj_cfg=v3, population_mean=None)
        self.assertLess(td_v3["prob_yes"], td_v3_no_prior["prob_yes"])
        self.assertLess(td_v3["prob_yes"], td_v2["prob_yes"])
        # The prior is only applied to the configured rare-count stats
        rec_cfg = {**v3, "count_prior_stats": ["anytime_tds"]}
        pdf_rec = pdf.assign(receptions=[5.0] * n)
        a = project_player_prop_prob(pdf_rec, "receptions", "count", 5.0, proj_cfg=rec_cfg, population_mean=1.0)
        b = project_player_prop_prob(pdf_rec, "receptions", "count", 5.0, proj_cfg=rec_cfg, population_mean=None)
        self.assertEqual(a["prob_yes"], b["prob_yes"])

    def test_population_means_and_props_lab_summary(self) -> None:
        rng = np.random.default_rng(2)
        n = 400
        players = pd.DataFrame(
            {
                "season": 2026,
                "week": rng.integers(1, 15, n),
                "position": rng.choice(["WR", "RB"], n),
                "targets": rng.integers(0, 12, n).astype(float),
                "carries": rng.integers(0, 12, n).astype(float),
                "attempts": 0.0,
                "passing_yards": 0.0,
                "passing_tds": 0.0,
                "interceptions": 0.0,
                "receptions": rng.integers(0, 9, n).astype(float),
                "receiving_yards": rng.gamma(2.0, 25.0, n),
                "rushing_yards": rng.gamma(2.0, 20.0, n),
                "anytime_tds": rng.binomial(1, 0.3, n).astype(float),
                "scrimmage_yards": rng.gamma(2.0, 40.0, n),
            }
        )
        pop = compute_population_prop_means(players)
        self.assertIn(("WR", "anytime_tds"), pop)
        self.assertTrue(0.1 < pop[("WR", "anytime_tds")] < 0.5)
        self.assertNotIn(("QB", "passing_yards"), pop)

        # Overconfident probabilities must show a calibration slope well below 1
        true_p = rng.uniform(0.3, 0.7, 4000)
        hit = (rng.random(4000) < true_p).astype(int)
        over = np.clip(0.5 + 2.2 * (true_p - 0.5), 0.02, 0.98)
        mk = lambda p: pd.DataFrame({"prob": p, "hit": hit, "prop_type": "REC"})
        s_over, s_good = summarize_props_eval(mk(over)), summarize_props_eval(mk(true_p))
        self.assertLess(s_over["overall"]["calibration_slope"], 0.7)
        self.assertGreater(s_good["overall"]["calibration_slope"], 0.8)
        self.assertLess(s_good["overall"]["log_loss"], s_over["overall"]["log_loss"])


if __name__ == "__main__":
    unittest.main()
