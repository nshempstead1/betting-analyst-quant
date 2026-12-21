"""Comprehensive unit & integration tests across Stages 1-6, ratings, simulators, ensemble, and +EV scanner."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from betting_analyst.bet_tracker import format_clv_dashboard, format_sgp_report
from betting_analyst.ev_scanner import (
    format_play_card,
    normalize_team_code,
    odds_events_to_slate,
    project_upcoming_matchup,
    scan_slate_for_ev,
)
from betting_analyst.polymarket import (
    PolymarketEVPlay,
    format_polymarket_card,
    parse_polymarket_events,
    polymarket_ev_pct,
    polymarket_kelly_fraction,
    scan_polymarket_quotes,
)
from betting_analyst.polymarket_clob import (
    analyze_orderbook,
    enrich_plays_with_clob_and_exposure,
    format_enriched_clob_card,
    stage_maker_orders,
)
from betting_analyst.models import MultiSportEnsemble, run_walk_forward_backtest
from betting_analyst.stage1_odds import (
    american_to_decimal,
    consensus_fair_prob,
    decimal_to_american,
    edge_metrics,
    expected_value,
    format_odds_report,
    kelly_fraction,
    portfolio_kelly,
    prob_to_american,
    remove_vig,
    remove_vig_multiway,
    remove_vig_power,
    remove_vig_shin,
    validate_sgp_legs,
)
from betting_analyst.stage2_clv import (
    BetRecord,
    append_bet_record,
    bankroll_performance,
    clv_significance_report,
    compute_clv,
    compute_novig_clv,
    expected_roi_from_close,
    load_bets_csv,
    summarize_bets,
)
from betting_analyst.stage3_ingest import parse_odds_api_events, summarize_market_consensus
from betting_analyst.stage4_sports.nba import NBATeamProfile, evaluate_nba_matchup, project_nba_game
from betting_analyst.stage4_sports.nfl import NFLTeamProfile, evaluate_nfl_matchup, project_nfl_game
from betting_analyst.stage4_sports.nhl import NHLTeamProfile, evaluate_nhl_matchup, project_nhl_game
from betting_analyst.stage4_sports.ratings import DynamicEloEngine, GameScoreObs, fit_ridge_efficiency
from betting_analyst.model_lab import ConfigurableEnsemble, derive_sport_features, load_model_config
from betting_analyst.ncaab_data import (
    build_team_matcher,
    load_optional_kenpom_csv,
    project_kenpom_matchup,
    resolve_ncaab_team,
)
from betting_analyst.sharp_consensus import (
    lookup_sharp_market_prob,
    parse_sharp_consensus,
)
from betting_analyst.pm_us_paper import (
    DEFAULT_SPORT_CONFIGS,
    _compute_maker_bid,
    _match_game_override,
    diagnose_paper_ledger,
    load_game_overrides,
    parse_pm_us_cbb_event_markets,
    parse_pm_us_event_markets,
    polymarket_us_fee_adj_ev_pct,
    polymarket_us_gross_fee,
    polymarket_us_kelly,
    resolve_pm_us_team,
)
from betting_analyst.pm_us_props import (
    compute_opponent_defense_multipliers,
    detect_inverted_prop_rungs,
    diagnose_props_ledger,
    normalize_player_name,
    parse_pm_us_nfl_player_props,
    project_player_prop_prob,
)
from betting_analyst.best_value import (
    format_best_value_board,
    rank_best_value_bets,
    score_best_value_play,
)
from betting_analyst.daemon_24x7 import decide_due_jobs, save_daily_health_report
from betting_analyst.dashboard import DASHBOARD_HTML, build_dashboard_payload, export_static_dashboard
from betting_analyst.pm_us_allocator import (
    allocate_budget_across_plays,
    build_watchlist_config,
    format_allocation_table,
)
from betting_analyst.pm_us_bot import (
    DEFAULT_BOT_CONFIG,
    OrderGateway,
    PersistentBotState,
    is_thursday_maintenance_window,
    load_bot_config,
    reconcile_on_startup,
    run_bot_cycle,
)
from betting_analyst.pm_us_trade import (
    compute_unit_ladder,
    convert_price_to_yes_decimal,
    execute_single_order_gateway,
    format_account_report,
    format_preview_table,
    prepare_and_preview_order,
    read_account_snapshot,
    reconcile_market_orders,
    retrieve_order_status,
    size_contracts_for_units,
    validate_tick_and_range,
)
from betting_analyst.stage5_sim import (
    simulate_correlated_sgp,
    simulate_nba_game,
    simulate_ncaab_game,
    simulate_nfl_game,
    simulate_nhl_game,
    simulate_normal_matchup,
)
from betting_analyst.stage6_calibrate import (
    GradedPrediction,
    PlattCalibrator,
    blend_with_market,
    brier_score,
    expected_calibration_error,
    log_loss,
    optimize_blend_weight,
    reliability_bins,
    update_feature_weights,
)


def _make_synthetic_sport_df(sport: str, n_games: int = 240, seed: int = 123) -> pd.DataFrame:
    """Create a realistic synthetic dataset with true underlying team strengths for leak-free pipeline tests."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i:02d}" for i in range(12)]
    true_strength = {t: float(rng.normal(0.0, 4.5 if sport != "NHL" else 0.55)) for t in teams}
    rows = []
    elo = DynamicEloEngine(sport)
    base_score = 22.5 if sport == "NFL" else (112.0 if sport == "NBA" else 3.0)
    noise_sd = 9.0 if sport == "NFL" else (10.5 if sport == "NBA" else 1.4)
    hfa = 1.8 if sport == "NFL" else (2.4 if sport == "NBA" else 0.2)

    for i in range(n_games):
        h, a = rng.choice(teams, size=2, replace=False)
        season = 2023 + (i // 120)
        elo.start_new_season(season)
        pre = elo.predict(h, a)
        exp_margin = (true_strength[h] - true_strength[a]) + hfa
        h_s = max(0.0, round(base_score + 0.5 * exp_margin + rng.normal(0, noise_sd * 0.7)))
        a_s = max(0.0, round(base_score - 0.5 * exp_margin + rng.normal(0, noise_sd * 0.7)))
        if h_s == a_s:
            h_s += 1.0
        elo.update(h, a, h_s, a_s, season=season)
        row = {
            "game_id": f"{sport}_{i:04d}",
            "season": season,
            "game_date": f"{season}-{(1 + (i % 10)):02d}-{(1 + (i % 25)):02d}",
            "home_team": h,
            "away_team": a,
            "home_score": h_s,
            "away_score": a_s,
            "home_win": int(h_s > a_s),
            "margin_home": h_s - a_s,
            "total_points": h_s + a_s,
            "neutral_site": 0,
            "rest_diff_home": float(rng.integers(-2, 3)),
            "home_prior_games": min(20, i // 6),
            "away_prior_games": min(20, i // 6),
            "home_prior_win_pct": float(np.clip(0.5 + true_strength[h] * 0.03 + rng.normal(0, 0.08), 0.1, 0.9)),
            "away_prior_win_pct": float(np.clip(0.5 + true_strength[a] * 0.03 + rng.normal(0, 0.08), 0.1, 0.9)),
            "elo_home_pre": pre["home_elo"],
            "elo_away_pre": pre["away_elo"],
            "elo_diff_home": pre["home_elo"] - pre["away_elo"],
            "elo_prob_home": pre["home_win_prob"],
            "elo_margin_home": pre["expected_margin_home"],
            "ridge_home_exp": base_score + 0.5 * exp_margin,
            "ridge_away_exp": base_score - 0.5 * exp_margin,
            "ridge_margin_home": exp_margin,
            "ridge_total_exp": 2.0 * base_score,
            "ridge_net_diff": true_strength[h] - true_strength[a],
            "home_is_b2b": int(rng.random() < 0.15),
            "away_is_b2b": int(rng.random() < 0.15),
            "home_is_3_in_4": int(rng.random() < 0.10),
            "away_is_3_in_4": int(rng.random() < 0.10),
        }
        if sport == "NFL":
            row.update(
                {
                    "home_pts_for_avg": base_score + 0.5 * true_strength[h],
                    "home_pts_against_avg": base_score - 0.5 * true_strength[h],
                    "away_pts_for_avg": base_score + 0.5 * true_strength[a],
                    "away_pts_against_avg": base_score - 0.5 * true_strength[a],
                    "home_pts_for_ewma": base_score + 0.5 * true_strength[h],
                    "home_pts_against_ewma": base_score - 0.5 * true_strength[h],
                    "away_pts_for_ewma": base_score + 0.5 * true_strength[a],
                    "away_pts_against_ewma": base_score - 0.5 * true_strength[a],
                    "home_pts_diff_ewma": true_strength[h],
                    "away_pts_diff_ewma": true_strength[a],
                    "home_off_epa_play_ewma": true_strength[h] * 0.02,
                    "away_off_epa_play_ewma": true_strength[a] * 0.02,
                    "home_def_epa_allowed_ewma": -true_strength[h] * 0.015,
                    "away_def_epa_allowed_ewma": -true_strength[a] * 0.015,
                    "is_dome": int(rng.random() < 0.3),
                    "is_divisional": int(rng.random() < 0.35),
                    "wind_mph": float(rng.uniform(0, 18)),
                    "temp_f": float(rng.uniform(30, 80)),
                }
            )
        elif sport == "NBA":
            row.update(
                {
                    "home_pts_for_avg": base_score + 0.5 * true_strength[h],
                    "home_pts_against_avg": base_score - 0.5 * true_strength[h],
                    "away_pts_for_avg": base_score + 0.5 * true_strength[a],
                    "away_pts_against_avg": base_score - 0.5 * true_strength[a],
                    "home_ortg_ewma": 114.0 + 0.6 * true_strength[h],
                    "away_ortg_ewma": 114.0 + 0.6 * true_strength[a],
                    "home_drtg_ewma": 114.0 - 0.5 * true_strength[h],
                    "away_drtg_ewma": 114.0 - 0.5 * true_strength[a],
                    "home_net_rtg_ewma": 1.1 * true_strength[h],
                    "away_net_rtg_ewma": 1.1 * true_strength[a],
                    "home_pace_ewma": 99.0 + float(rng.normal(0, 2.0)),
                    "away_pace_ewma": 99.0 + float(rng.normal(0, 2.0)),
                    "home_efg_pct_ewma": 0.54 + 0.004 * true_strength[h],
                    "away_efg_pct_ewma": 0.54 + 0.004 * true_strength[a],
                    "home_opp_efg_pct_ewma": 0.54 - 0.003 * true_strength[h],
                    "away_opp_efg_pct_ewma": 0.54 - 0.003 * true_strength[a],
                    "home_tov_pct_ewma": 13.5,
                    "away_tov_pct_ewma": 13.5,
                    "home_orb_pct_ewma": 25.0,
                    "away_orb_pct_ewma": 25.0,
                    "home_ftr_ewma": 0.25,
                    "away_ftr_ewma": 0.25,
                    "home_fg3a_rate_ewma": 0.40,
                    "away_fg3a_rate_ewma": 0.40,
                    "home_opp_3p_pct_ewma": 0.365 + float(rng.normal(0, 0.015)),
                    "away_opp_3p_pct_ewma": 0.365 + float(rng.normal(0, 0.015)),
                    "altitude_home": int(h == "T00"),
                }
            )
        else:
            row.update(
                {
                    "home_goals_for_avg": 3.0 + 0.5 * true_strength[h],
                    "home_goals_against_avg": 3.0 - 0.5 * true_strength[h],
                    "away_goals_for_avg": 3.0 + 0.5 * true_strength[a],
                    "away_goals_against_avg": 3.0 - 0.5 * true_strength[a],
                    "home_goals_for_ewma": 3.0 + 0.5 * true_strength[h],
                    "away_goals_for_ewma": 3.0 + 0.5 * true_strength[a],
                    "home_goals_against_ewma": 3.0 - 0.5 * true_strength[h],
                    "away_goals_against_ewma": 3.0 - 0.5 * true_strength[a],
                    "home_goal_diff_ewma": true_strength[h],
                    "away_goal_diff_ewma": true_strength[a],
                    "home_shots_for_ewma": 30.0 + 2.5 * true_strength[h],
                    "away_shots_for_ewma": 30.0 + 2.5 * true_strength[a],
                    "home_shots_against_ewma": 30.0 - 2.0 * true_strength[h],
                    "away_shots_against_ewma": 30.0 - 2.0 * true_strength[a],
                    "home_shot_share_ewma": 50.0 + 4.5 * true_strength[h],
                    "away_shot_share_ewma": 50.0 + 4.5 * true_strength[a],
                    "home_sh_pct_ewma": 10.0,
                    "away_sh_pct_ewma": 10.0,
                    "home_sv_pct_ewma": 90.0,
                    "away_sv_pct_ewma": 90.0,
                    "home_pdo_ewma": 100.0 + float(rng.normal(0, 1.5)),
                    "away_pdo_ewma": 100.0 + float(rng.normal(0, 1.5)),
                    "home_pp_pct_ewma": 21.0 + 2.0 * true_strength[h],
                    "away_pp_pct_ewma": 21.0 + 2.0 * true_strength[a],
                    "home_pk_pct_ewma": 79.0 + 2.0 * true_strength[h],
                    "away_pk_pct_ewma": 79.0 + 2.0 * true_strength[a],
                    "home_faceoff_pct_ewma": 50.0,
                    "away_faceoff_pct_ewma": 50.0,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


class TestBettingAnalyst(unittest.TestCase):
    def test_stage1_odds_and_sgp(self) -> None:
        self.assertAlmostEqual(american_to_decimal(-110), 1.90909, places=4)
        self.assertEqual(decimal_to_american(2.5), 150)
        self.assertEqual(prob_to_american(0.5), 100)
        self.assertLess(prob_to_american(0.6), -140)

        fair_a, fair_b, _ = remove_vig(-110, -110)
        self.assertAlmostEqual(fair_a, 0.5)
        self.assertAlmostEqual(fair_b, 0.5)

        # Favorite-longshot bias: Power and Shin assign higher fair prob to heavy fav than multiplicative
        mult_fav, _, _ = remove_vig(-300, 240)
        pow_fav, pow_dog, _ = remove_vig_power(-300, 240)
        shin_fav, shin_dog, _ = remove_vig_shin(-300, 240)
        self.assertAlmostEqual(pow_fav + pow_dog, 1.0, places=6)
        self.assertAlmostEqual(shin_fav + shin_dog, 1.0, places=6)
        self.assertGreater(pow_fav, mult_fav)
        self.assertGreater(shin_fav, mult_fav)

        # 3-way NHL regulation devig
        fair_3, hold_3 = remove_vig_multiway([120, 320, 175], method="power")
        self.assertAlmostEqual(sum(fair_3), 1.0, places=6)
        self.assertGreater(hold_3, 0.0)

        # Consensus fair prob across books
        cons_a, cons_b, _ = consensus_fair_prob([(-110, -110), (-115, -105)], weights=[3.0, 1.0])
        self.assertAlmostEqual(cons_a + cons_b, 1.0, places=6)
        self.assertGreater(cons_a, 0.5)

        self.assertGreater(expected_value(0.55, -110, 100.0), 0.0)
        self.assertGreater(kelly_fraction(0.55, -110, 0.25), 0.0)
        self.assertEqual(len(validate_sgp_legs("NBA", ["heavy_favorite_blowout", "starter_4q_over"])), 1)
        self.assertEqual(len(validate_sgp_legs("NHL", ["favorite_puckline_minus_1_5", "game_goes_to_ot"])), 1)

        # Portfolio Kelly exposure cap
        opps = [{"model_prob": 0.65, "american_odds": -110} for _ in range(10)]
        stakes = portfolio_kelly(opps, kelly_mult=0.25, max_bet_pct=0.03, max_total_exposure=0.12)
        self.assertLessEqual(sum(stakes), 0.120001)
        self.assertTrue(all(s <= 0.03 for s in stakes))

        metrics = edge_metrics(0.55, -110, opp_odds=-110)
        self.assertAlmostEqual(metrics["ev_pct"], 5.0, places=2)
        self.assertAlmostEqual(metrics["edge_vs_fair_pct"], 5.0, places=2)

        report_no_opp = format_odds_report(-110, 0.55)
        self.assertIn("Implied: 52.38%", report_no_opp)
        self.assertNotIn("No-Vig Fair:", report_no_opp)

        report_with_opp = format_odds_report(-110, 0.55, opp_odds=-110)
        self.assertIn("No-Vig Fair: 50.00% (Opp: 50.00%, Hold: 4.76%)", report_with_opp)
        self.assertIn("Edge vs Fair: +5.00%", report_with_opp)
        self.assertIn("EV ($100): $+5.00", report_with_opp)
        self.assertIn("0.25x Kelly: 1.38%", report_with_opp)

    def test_stage2_clv_summary_and_analytics(self) -> None:
        self.assertGreater(compute_clv(-108, -115), 0.0)
        self.assertGreater(compute_novig_clv(-105, -120, 100), 0.0)
        self.assertGreater(expected_roi_from_close(-105, -120, 100), 0.0)

        csv_path = Path(__file__).resolve().parents[1] / "data" / "sample_bets.csv"
        bets = load_bets_csv(csv_path)
        summary = summarize_bets(bets)
        self.assertEqual(summary["ALL"]["bets"], 4.0)
        self.assertGreater(summary["ALL"]["avg_clv_pct"], 0.0)

        sig = clv_significance_report(bets)
        self.assertEqual(sig["n_bets"], 4.0)
        self.assertGreater(sig["mean_clv_pct"], 0.0)

        perf = bankroll_performance(bets, starting_bankroll=1000.0)
        self.assertGreater(perf["ending_bankroll"], 1000.0)
        self.assertGreaterEqual(perf["max_drawdown_pct"], 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "bets.csv"
            append_bet_record(log_file, BetRecord("NFL", "ml", -108, -118, 50.0, True, 0.56, -102, "g1"))
            loaded = load_bets_csv(log_file)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].closing_opp_odds, -102)

    def test_stage3_odds_parser_and_consensus(self) -> None:
        sample_events = [
            {
                "id": "ev1",
                "commence_time": "2026-11-01T18:00:00Z",
                "home_team": "BUF",
                "away_team": "NYJ",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "BUF", "price": -140},
                                    {"name": "NYJ", "price": 124},
                                ],
                            }
                        ],
                    },
                    {
                        "key": "draftkings",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "BUF", "price": -135},
                                    {"name": "NYJ", "price": 115},
                                ],
                            }
                        ],
                    },
                ],
            }
        ]
        quotes = parse_odds_api_events(sample_events, "NFL")
        self.assertEqual(len(quotes), 4)
        cons = summarize_market_consensus(quotes)
        buf_mkt = cons[("ev1", "h2h", "BUF", None)]
        self.assertEqual(buf_mkt["best_book"], "draftkings")
        self.assertEqual(buf_mkt["best_price"], -135)
        self.assertGreater(buf_mkt["consensus_fair_prob"], 0.55)

    def test_stage4_sport_modules_and_ratings(self) -> None:
        nfl_away = NFLTeamProfile("NYJ", -0.05, 0.02, 0.22, 0.28, 0.50, "limited")
        nfl_home = NFLTeamProfile("BUF", 0.14, -0.04, 0.29, 0.19, 0.64, "elite")
        nfl = evaluate_nfl_matchup(nfl_away, nfl_home, wind_mph=18.0)
        self.assertTrue(len(nfl["calibration_flags"]) >= 2)
        nfl_proj = project_nfl_game(nfl_away, nfl_home, wind_mph=18.0)
        self.assertGreater(nfl_proj.projected_margin_home, 3.0)
        self.assertLess(nfl_proj.feature_contributions["weather_total_pts"], 0.0)

        nba_away = NBATeamProfile("WAS", 102.0, 109.0, 118.0, 0.52, is_road_b2b=True)
        nba_home = NBATeamProfile("BOS", 98.0, 121.0, 108.0, 0.58, is_road_b2b=False)
        nba = evaluate_nba_matchup(nba_away, nba_home, consensus_spread_home=-13.5)
        self.assertTrue(len(nba["calibration_flags"]) >= 2)
        nba_proj = project_nba_game(nba_away, nba_home, consensus_spread_home=-13.5)
        self.assertGreater(nba_proj.projected_margin_home, 10.0)

        nhl_away = NHLTeamProfile("CHI", 45.5, 44.0, -4.2, 18.0, 76.0, is_b2b_backup=True, pdo_5v5=102.8)
        nhl_home = NHLTeamProfile("EDM", 54.0, 55.0, 6.5, 27.0, 81.0, is_b2b_backup=False, pdo_5v5=98.2)
        nhl = evaluate_nhl_matchup(nhl_away, nhl_home)
        self.assertGreater(nhl["xgf_edge_home"], 0.0)
        nhl_proj = project_nhl_game(nhl_away, nhl_home)
        self.assertGreater(nhl_proj.lambda_home_reg, nhl_proj.lambda_away_reg)

        # Elo & Ridge Opponent-Adjusted Rating Engines
        elo = DynamicEloEngine("NFL")
        elo.update("KC", "LV", 31, 17, season=2024)
        self.assertGreater(elo.get_rating("KC"), elo.get_rating("LV"))

        obs = [
            GameScoreObs("A", "B", 28, 14),
            GameScoreObs("A", "C", 24, 17),
            GameScoreObs("B", "C", 20, 21),
            GameScoreObs("C", "A", 14, 27),
        ]
        ridge = fit_ridge_efficiency(obs, alpha=2.0, decay_half_life=10.0)
        self.assertGreater(ridge.net_rating("A"), ridge.net_rating("B"))

    def test_stage5_sport_specific_simulators_and_sgp(self) -> None:
        sim = simulate_normal_matchup(114.0, 108.0, 11.0, 11.0, n_sims=2000)
        self.assertGreater(sim["home_win_prob"], 0.5)

        nfl_sim = simulate_nfl_game(25.5, 20.0, n_sims=10_000, seed=42)
        self.assertGreater(nfl_sim["home_win_prob"], 0.60)
        self.assertGreater(nfl_sim["key_number_freq"]["3"], 0.05)  # NFL key number 3 mass
        self.assertIn("-3.0", nfl_sim["spreads"])

        nba_sim = simulate_nba_game(118.0, 108.0, projected_pace=100.0, n_sims=10_000, seed=42)
        self.assertGreater(nba_sim["home_win_prob"], 0.70)
        self.assertGreater(nba_sim["blowout_15plus_prob"], 0.20)

        nhl_sim = simulate_nhl_game(3.3, 2.5, n_sims=10_000, seed=42)
        self.assertGreater(nhl_sim["home_win_prob"], 0.58)
        self.assertAlmostEqual(
            nhl_sim["reg_home_win_prob"] + nhl_sim["reg_draw_prob"] + nhl_sim["reg_away_win_prob"],
            1.0,
            places=4,
        )
        self.assertGreater(nhl_sim["ot_rate"], 0.12)

        sgp = simulate_correlated_sgp(
            "NFL",
            leg_probs=[0.55, 0.55],
            corr_matrix=[[1.0, 0.5], [0.5, 1.0]],
            leg_tags=["heavy_favorite_blowout", "favorite_rb_under_volume"],
            n_sims=10_000,
        )
        self.assertGreater(sgp["correlated_prob"], sgp["independent_prob"])
        self.assertEqual(len(sgp["conflict_warnings"]), 1)

    def test_stage6_calibration_ensemble_and_ev_scanner(self) -> None:
        preds = [
            GradedPrediction("g1", "NFL", 0.65, 1, 0.9),
            GradedPrediction("g2", "NBA", 0.55, 0, 0.4),
        ]
        self.assertLess(brier_score(preds), 0.25)
        self.assertGreater(log_loss(preds), 0.0)
        self.assertGreaterEqual(expected_calibration_error(preds, n_bins=5), 0.0)
        self.assertTrue(len(reliability_bins(preds, n_bins=5)) >= 1)

        updated = update_feature_weights({"epa": 0.5, "pressure": 0.5}, {"epa": -0.5, "pressure": 0.5})
        self.assertAlmostEqual(sum(updated.values()), 1.0, places=3)

        # Platt calibration & Bayesian market blending
        rng = np.random.default_rng(7)
        p_raw = rng.uniform(0.2, 0.8, size=120)
        y = (rng.random(120) < p_raw).astype(int)
        cal = PlattCalibrator().fit(p_raw, y)
        self.assertTrue(cal.is_fitted)
        self.assertTrue(0.0 < cal.predict_one(0.6) < 1.0)

        blended = blend_with_market(0.65, 0.55, model_weight=0.4)
        self.assertTrue(0.55 < blended < 0.65)
        opt_w, opt_ll = optimize_blend_weight(p_raw, np.full(120, 0.5), y)
        self.assertTrue(0.0 <= opt_w <= 1.0)
        self.assertGreater(opt_ll, 0.0)

        # End-to-end Walk-Forward Backtest & +EV Scanner on synthetic NFL dataset
        df_nfl = _make_synthetic_sport_df("NFL", n_games=220, seed=42)
        bt = run_walk_forward_backtest(df_nfl, "NFL", warmup_frac=0.5, n_refits=3, mc_sims_per_game=1000)
        self.assertTrue(bt["metrics"]["oos_eval_games"] > 50)
        self.assertLess(
            bt["metrics"]["models"]["final_ml_plus_mc_hybrid"]["log_loss"],
            bt["metrics"]["models"]["public_win_rate_baseline"]["log_loss"],
        )

        ens = MultiSportEnsemble("NFL").fit(df_nfl)
        proj = project_upcoming_matchup("NFL", "T00", "T01", df_nfl, ens, n_sims=2000)
        self.assertIn("hybrid_prob_home", proj)

        # Deliberately soft odds (+250 on a strong favorite) should surface a +EV play
        slate = [
            {
                "home_team": "T00",
                "away_team": "T01",
                "bookmaker": "softbook",
                "home_ml": 250 if proj["hybrid_prob_home"] > 0.5 else -110,
                "away_ml": -110 if proj["hybrid_prob_home"] > 0.5 else 250,
            }
        ]
        plays = scan_slate_for_ev("NFL", slate, df_nfl, ens, min_ev_pct=1.0, min_edge_pct=1.0, n_sims=2000)
        self.assertTrue(len(plays) >= 1)
        self.assertIn("EV%", format_play_card(plays))

    def test_live_odds_line_shopping_and_bet_tracker(self) -> None:
        self.assertEqual(normalize_team_code("NFL", "Los Angeles Rams"), "LA")
        self.assertEqual(normalize_team_code("NBA", "LA Clippers"), "LAC")
        self.assertEqual(normalize_team_code("NHL", "Montréal Canadiens"), "MTL")
        self.assertEqual(normalize_team_code("NHL", "Utah Mammoth"), "UTA")

        mock_events = [
            {
                "id": "live1",
                "commence_time": "2026-12-08T01:00:00Z",
                "home_team": "Boston Celtics",
                "away_team": "New York Knicks",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "markets": [
                            {"key": "h2h", "outcomes": [{"name": "Boston Celtics", "price": -190}, {"name": "New York Knicks", "price": 165}]},
                            {"key": "spreads", "outcomes": [{"name": "Boston Celtics", "price": -108, "point": -4.5}, {"name": "New York Knicks", "price": -106, "point": 4.5}]},
                            {"key": "totals", "outcomes": [{"name": "Over", "price": -105, "point": 224.5}, {"name": "Under", "price": -109, "point": 224.5}]},
                        ],
                    },
                    {
                        "key": "draftkings",
                        "markets": [
                            {"key": "h2h", "outcomes": [{"name": "Boston Celtics", "price": -175}, {"name": "New York Knicks", "price": 150}]},
                            {"key": "spreads", "outcomes": [{"name": "Boston Celtics", "price": -105, "point": -4.5}, {"name": "New York Knicks", "price": -115, "point": 4.5}]},
                            {"key": "totals", "outcomes": [{"name": "Over", "price": -110, "point": 224.5}, {"name": "Under", "price": -110, "point": 224.5}]},
                        ],
                    },
                ],
            }
        ]
        slate = odds_events_to_slate(mock_events, "NBA")
        self.assertEqual(len(slate), 1)
        self.assertEqual(slate[0]["home_team"], "BOS")
        self.assertEqual(slate[0]["away_team"], "NYK")
        # Line shopper should pick DraftKings' better -175 over Pinnacle's -190 for BOS ML
        self.assertEqual(slate[0]["home_ml"], -175)
        self.assertEqual(slate[0]["home_ml_book"], "draftkings")
        self.assertEqual(slate[0]["spread_home"], -4.5)
        self.assertEqual(slate[0]["home_spread_odds"], -105)
        self.assertEqual(slate[0]["total_line"], 224.5)

        csv_path = Path(__file__).resolve().parents[1] / "data" / "sample_bets.csv"
        dash = format_clv_dashboard(csv_path)
        self.assertIn("CLV Significance:", dash)
        self.assertIn("Bankroll:", dash)

        sgp_rep = format_sgp_report(
            "NFL",
            [0.55, 0.52],
            corr=0.45,
            book_odds=240,
            tags=["heavy_favorite_blowout", "favorite_rb_under_volume"],
            n_sims=5_000,
        )
        self.assertIn("Correlated Hit Prob", sgp_rep)
        self.assertIn("SGP SCRIPT CONFLICT WARNINGS:", sgp_rep)

    def test_polymarket_parser_math_and_scanner(self) -> None:
        # Exact Polymarket binary share math: 58% win prob bought at 50c => +16% EV, full Kelly = 16%, 0.25x = 4%
        self.assertAlmostEqual(polymarket_ev_pct(0.58, 0.50), 16.0, places=4)
        self.assertAlmostEqual(polymarket_kelly_fraction(0.58, 0.50, fraction=0.25), 0.04, places=4)
        self.assertEqual(polymarket_kelly_fraction(0.45, 0.50, fraction=0.25), 0.0)

        mock_pm_events = [
            {
                "id": "pm1",
                "slug": "nhl-las-mon-2026-12-08",
                "title": "Golden Knights vs. Canadiens",
                "endDate": "2026-12-09T00:00:00Z",
                "markets": [
                    {
                        "question": "Golden Knights vs. Canadiens",
                        "sportsMarketType": "moneyline",
                        "line": None,
                        "outcomes": '["Golden Knights", "Canadiens"]',
                        "outcomePrices": '["0.58", "0.42"]',
                        "bestBid": 0.57,
                        "bestAsk": 0.59,
                        "volumeNum": 52000.0,
                    },
                    {
                        "question": "Spread: Golden Knights (-1.5)",
                        "sportsMarketType": "spreads",
                        "line": -1.5,
                        "outcomes": '["Golden Knights", "Canadiens"]',
                        "outcomePrices": '["0.36", "0.64"]',
                        "bestBid": 0.35,
                        "bestAsk": 0.37,
                        "volumeNum": 12000.0,
                    },
                    {
                        "question": "Golden Knights vs. Canadiens: O/U 6.0",
                        "sportsMarketType": "totals",
                        "line": 6.0,
                        "outcomes": '["Over", "Under"]',
                        "outcomePrices": '["0.51", "0.49"]',
                        "bestBid": 0.50,
                        "bestAsk": 0.52,
                        "volumeNum": 8500.0,
                    },
                    {
                        "question": "1st Period Winner: Golden Knights vs Canadiens",
                        "sportsMarketType": "moneyline",
                        "line": None,
                        "outcomes": '["Golden Knights", "Canadiens"]',
                        "outcomePrices": '["0.50", "0.50"]',
                        "bestBid": 0.49,
                        "bestAsk": 0.51,
                        "volumeNum": 1500.0,
                    },
                ],
            }
        ]
        quotes = parse_polymarket_events(mock_pm_events, "NHL", min_volume_usd=1000.0)
        # 1st Period market should be excluded, leaving 3 full-game markets (ML, SPREAD, TOTAL)
        self.assertEqual(len(quotes), 3)
        self.assertEqual(quotes[0].away_team, "VGK")
        self.assertEqual(quotes[0].home_team, "MTL")
        self.assertAlmostEqual(quotes[0].ask_b, 0.43, places=4)  # 1 - bestBid(0.57)
        self.assertAlmostEqual(quotes[0].bid_b, 0.41, places=4)  # 1 - bestAsk(0.59)

        # Verify end-to-end Polymarket scan on synthetic NHL dataset with a mispriced market
        df_nhl = _make_synthetic_sport_df("NHL", n_games=200, seed=99)
        ens_nhl = MultiSportEnsemble("NHL").fit(df_nhl)
        mispriced_events = [
            {
                "id": "pm2",
                "slug": "nhl-t00-t01-2026-12-08",
                "title": "T00 vs. T01",
                "endDate": "2026-12-09T00:00:00Z",
                "markets": [
                    {
                        "question": "T00 vs. T01",
                        "sportsMarketType": "moneyline",
                        "line": None,
                        "outcomes": '["T00", "T01"]',
                        "outcomePrices": '["0.20", "0.80"]',
                        "bestBid": 0.19,
                        "bestAsk": 0.21,
                        "volumeNum": 15000.0,
                    }
                ],
            }
        ]
        q_mis = parse_polymarket_events(mispriced_events, "NHL")
        plays = scan_polymarket_quotes("NHL", q_mis, df_nhl, ens_nhl, min_ev_pct=1.0, min_edge_pts=1.0, n_sims=2000)
        self.assertTrue(len(plays) >= 1)
        card = format_polymarket_card(plays)
        self.assertIn("https://polymarket.com/event/nhl-t00-t01-2026-12-08", card)

    def test_polymarket_clob_depth_dedup_and_dry_run_staging(self) -> None:
        mock_book = {
            "bids": [{"price": "0.49", "size": "100"}, {"price": "0.48", "size": "200"}],
            "asks": [
                {"price": "0.50", "size": "40"},   # $20 available at 50c
                {"price": "0.52", "size": "100"},  # $52 available at 52c
                {"price": "0.55", "size": "100"},
            ],
        }
        depth = analyze_orderbook(mock_book, token_id="tok_123", target_usd=30.0)
        self.assertAlmostEqual(depth.best_bid, 0.49, places=4)
        self.assertAlmostEqual(depth.best_ask, 0.50, places=4)
        self.assertAlmostEqual(depth.spread_cents, 1.0, places=2)
        self.assertGreater(depth.vwap_ask, 0.50)  # Spilled $10 into the 52c level
        self.assertGreater(depth.slippage_cents, 0.0)
        self.assertTrue(depth.liquidity_ok)

        p1 = PolymarketEVPlay(
            sport="NHL",
            matchup="SJS @ LAK",
            event_slug="nhl-sj-lak-2026-12-09",
            market_type="ML",
            selection="SJS",
            line=None,
            ask_cents=34.0,
            bid_cents=33.0,
            maker_bid_cents=33.0,
            mid_prob=0.335,
            raw_model_prob=0.41,
            blended_prob=0.371,
            fair_cents=37.1,
            edge_pts=3.1,
            taker_ev_pct=9.12,
            maker_ev_pct=12.42,
            kelly_pct=1.4,
            recommended_usd=18.0,
            est_shares=52.9,
            volume_usd=10470.0,
            sim_away_score=2.8,
            sim_home_score=3.4,
            confidence_tier="A+ (Strong)",
            notes="Elo 1426 @ 1478",
            token_id="tok_sjs",
        )
        p2 = PolymarketEVPlay(**{**p1.__dict__, "selection": "TOR", "token_id": "tok_tor", "matchup": "TOR @ DAL"})

        enriched = enrich_plays_with_clob_and_exposure(
            [p1, p2],
            held_token_ids={"tok_sjs"},
            open_order_token_ids=set(),
            fetch_depth=False,
        )
        self.assertTrue(enriched[0].already_exposed)
        self.assertFalse(enriched[1].already_exposed)
        self.assertIn("HOLDING", format_enriched_clob_card(enriched))

        # Dry-run stager must skip held position (p1) and respect max_order_usd cap on p2
        staged = stage_maker_orders(enriched, account=None, execute=False, max_order_usd=12.0, max_session_usd=50.0)
        self.assertEqual(len(staged), 1)
        self.assertEqual(staged[0]["selection"], "TOR")
        self.assertEqual(staged[0]["status"], "DRY_RUN")
        self.assertLessEqual(staged[0]["cost_usd"], 12.1)

    def test_ncaab_lab_and_pm_us_paper_trading(self) -> None:
        # 1. Official Polymarket US taker fee math: 0.0695 * 100 * 0.50 * 0.50 = $1.7375 -> $1.74 ceiling
        self.assertAlmostEqual(polymarket_us_gross_fee(100.0, 0.50, round_up_cent=True), 1.74, places=2)
        ev_pct, fee_c = polymarket_us_fee_adj_ev_pct(0.58, 0.50)
        self.assertGreater(fee_c, 0.015)
        self.assertGreater(ev_pct, 10.0)
        self.assertGreater(polymarket_us_kelly(0.58, 0.50), 0.0)
        self.assertEqual(polymarket_us_kelly(0.50, 0.50), 0.0)

        # 2. Team matcher resolves Polymarket US / broadcast aliases to BartTorvik D1 names
        matcher = build_team_matcher(["UMass Lowell", "Sacred Heart", "Connecticut", "Sam Houston St.", "Duke"])
        self.assertEqual(resolve_ncaab_team("UML", matcher), "UMass Lowell")
        self.assertEqual(resolve_ncaab_team("Connecticut Huskies", matcher), "Connecticut")
        self.assertEqual(resolve_ncaab_team("Sam Houston", matcher), "Sam Houston St.")
        self.assertEqual(resolve_ncaab_team("Duke Blue Devils", matcher), "Duke")

        # 3. NCAAB 40-min Monte Carlo simulator
        sim = simulate_ncaab_game(76.0, 68.0, projected_pace=69.0, n_sims=6_000, seed=7)
        self.assertGreater(sim["home_win_prob"], 0.68)
        self.assertIn("-6.5", sim["spreads"])

        # 4. Polymarket US CBB event parser (ignores 1st-half markets, parses full-game ML/Spread/Total)
        mock_ev = {
            "slug": "cbb-maslow-sacred-2026-12-09",
            "title": "UML vs. Sacred Heart",
            "startTime": "2026-12-09T16:00:00Z",
            "markets": [
                {
                    "slug": "aec-cbb-maslow-sacred-2026-12-09",
                    "sportsMarketType": "basketball_team_full_game_winner",
                    "status": "MARKET_STATUS_OPEN",
                    "line": None,
                    "bestBidQuote": {"value": "0.6400"},
                    "bestAskQuote": {"value": "0.6500"},
                    "orderPriceMinTickSize": 0.01,
                    "minimumTradeQty": 0.01,
                },
                {
                    "slug": "asc-cbb-maslow-sacred-2026-12-09-neg-3pt5",
                    "sportsMarketType": "basketball_team_full_game_spread",
                    "status": "MARKET_STATUS_OPEN",
                    "line": -3.5,
                    "bestBidQuote": {"value": "0.5300"},
                    "bestAskQuote": {"value": "0.5400"},
                    "orderPriceMinTickSize": 0.01,
                    "minimumTradeQty": 0.01,
                },
                {
                    "slug": "asc-cbb-maslow-sacred-2026-12-09-fh-neg-1pt5",
                    "sportsMarketType": "basketball_team_first_half_spread",
                    "status": "MARKET_STATUS_OPEN",
                    "line": -1.5,
                    "bestBidQuote": {"value": "0.5100"},
                    "bestAskQuote": {"value": "0.5600"},
                },
                {
                    "slug": "tsc-cbb-maslow-sacred-2026-12-09-143pt5",
                    "sportsMarketType": "basketball_team_full_game_total",
                    "status": "MARKET_STATUS_OPEN",
                    "line": 143.5,
                    "bestBidQuote": {"value": "0.4900"},
                    "bestAskQuote": {"value": "0.5100"},
                    "orderPriceMinTickSize": 0.01,
                    "minimumTradeQty": 0.01,
                },
            ],
        }
        mkts = parse_pm_us_cbb_event_markets(mock_ev, "UMass Lowell", "Sacred Heart")
        self.assertEqual(len(mkts), 3)
        self.assertEqual({m["market_type"] for m in mkts}, {"ML", "SPREAD", "TOTAL"})

        # 5. Editable config loads & fits cleanly on synthetic basketball dataset
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "models" / "ncaab_v1.json"
        cfg = load_model_config(cfg_path)
        self.assertEqual(cfg["model_version"], "ncaab_v1")
        df_syn = _make_synthetic_sport_df("NBA", n_games=180, seed=19)
        ens = ConfigurableEnsemble(cfg).fit(df_syn)
        drivers = ens.explain_single_row(df_syn.iloc[[0]], top_k=3)
        self.assertEqual(len(drivers), 3)

        # 6. Diagnose handles empty/settled temp ledger cleanly
        with tempfile.TemporaryDirectory() as tmpdir:
            lp = Path(tmpdir) / "ledger.jsonl"
            lp.write_text(
                '{"trade_id":"t1","model_version":"ncaab_v1","market_type":"ML","confidence_tier":"A (Solid)",'
                '"status":"WON","paper_stake_usd":20.0,"paper_pnl_usd":25.0,"blended_prob":0.55,'
                '"actual_outcome":1,"brier":0.2025,"clv_cents":2.5}\n',
                encoding="utf-8",
            )
            diag = diagnose_paper_ledger(lp)
            self.assertIn("ncaab_v1", diag)
            self.assertIn("CLV=+2.50c", diag)

    def test_multi_sport_pm_us_models_and_paper_ledger(self) -> None:
        cfg_dir = Path(__file__).resolve().parents[1] / "configs" / "models"
        for fname, sport in (
            ("nfl_v1.json", "NFL"),
            ("nba_v1.json", "NBA"),
            ("nhl_v1.json", "NHL"),
            ("ncaab_v3.json", "NCAAB"),
        ):
            cfg = load_model_config(cfg_dir / fname)
            self.assertEqual(cfg["sport"], sport)
            pt = cfg["paper_trading"]
            self.assertFalse(pt["stake_check_injury"])
            self.assertGreaterEqual(pt["min_book_depth_usd"], 400.0)
            self.assertAlmostEqual(pt["main_line_min_price"], 0.28, places=2)
            self.assertAlmostEqual(pt["main_line_max_price"], 0.72, places=2)
            if sport != "NCAAB":
                df_syn = _make_synthetic_sport_df(sport, n_games=160, seed=31)
                ens = ConfigurableEnsemble(cfg).fit(df_syn)
                drivers = ens.explain_single_row(df_syn.iloc[[0]], top_k=3)
                self.assertEqual(len(drivers), 3)

        # Polymarket US team resolver quirks across all 4 sports
        nfl_known = {"MIN", "NE", "LA", "LAC", "KC", "BUF"}
        self.assertEqual(resolve_pm_us_team("NFL", "MIN Vikings", nfl_known), "MIN")
        self.assertEqual(resolve_pm_us_team("NFL", "NE Patriots", nfl_known), "NE")
        self.assertEqual(resolve_pm_us_team("NFL", "LA Rams", nfl_known), "LA")
        self.assertEqual(resolve_pm_us_team("NFL", "LA Chargers", nfl_known), "LAC")

        nba_known = {"GSW", "NOP", "NYK", "SAS", "LAC", "LAL", "MIL"}
        self.assertEqual(resolve_pm_us_team("NBA", "GS Warriors", nba_known), "GSW")
        self.assertEqual(resolve_pm_us_team("NBA", "NO Pelicans", nba_known), "NOP")
        self.assertEqual(resolve_pm_us_team("NBA", "LA Clippers", nba_known), "LAC")
        self.assertEqual(resolve_pm_us_team("NBA", "LA Lakers", nba_known), "LAL")

        nhl_known = {"ANA", "MTL", "VGK", "SJS", "TBL", "NJD", "LAK", "UTA"}
        self.assertEqual(resolve_pm_us_team("NHL", "ANA Ducks", nhl_known), "ANA")
        self.assertEqual(resolve_pm_us_team("NHL", "MON Canadiens", nhl_known), "MTL")
        self.assertEqual(resolve_pm_us_team("NHL", "LAS Golden Knights", nhl_known), "VGK")
        self.assertEqual(resolve_pm_us_team("NHL", "SJ Sharks", nhl_known), "SJS")
        self.assertEqual(resolve_pm_us_team("NHL", "TB Lightning", nhl_known), "TBL")
        self.assertEqual(resolve_pm_us_team("NHL", "UTA Mammoth", nhl_known), "UTA")

        ncaab_known = {"New Mexico St.", "Duke"}
        self.assertEqual(resolve_pm_us_team("NCAAB", "NM State", ncaab_known), "New Mexico St.")

        # NHL event parser handles ML, Spread, Total, and OT_PROP while dropping 1st-period markets
        mock_nhl_ev = {
            "slug": "nhl-ana-mon-2026-12-10",
            "title": "ANA Ducks vs. MTL Canadiens",
            "startTime": "2026-12-11T00:00:00Z",
            "markets": [
                {
                    "slug": "aec-nhl-ana-mon-2026-12-10",
                    "sportsMarketType": "hockey_team_full_game_winner",
                    "status": "MARKET_STATUS_OPEN",
                    "line": None,
                    "bestBidQuote": {"value": "0.4200"},
                    "bestAskQuote": {"value": "0.4400"},
                },
                {
                    "slug": "asc-nhl-ana-mon-2026-12-10-pos-1pt5",
                    "sportsMarketType": "hockey_team_full_game_spread",
                    "status": "MARKET_STATUS_OPEN",
                    "line": 1.5,
                    "bestBidQuote": {"value": "0.6400"},
                    "bestAskQuote": {"value": "0.6600"},
                },
                {
                    "slug": "tsc-nhl-ana-mon-2026-12-10-6pt5",
                    "sportsMarketType": "hockey_team_full_game_total",
                    "status": "MARKET_STATUS_OPEN",
                    "line": 6.5,
                    "bestBidQuote": {"value": "0.4800"},
                    "bestAskQuote": {"value": "0.5000"},
                },
                {
                    "slug": "ot-nhl-ana-mon-2026-12-10",
                    "sportsMarketType": "hockey_game_overtime",
                    "status": "MARKET_STATUS_OPEN",
                    "line": None,
                    "bestBidQuote": {"value": "0.2200"},
                    "bestAskQuote": {"value": "0.2400"},
                },
                {
                    "slug": "p1-nhl-ana-mon-2026-12-10",
                    "sportsMarketType": "hockey_team_first_period_winner",
                    "status": "MARKET_STATUS_OPEN",
                    "line": None,
                    "bestBidQuote": {"value": "0.4800"},
                    "bestAskQuote": {"value": "0.5200"},
                },
            ],
        }
        nhl_mkts = parse_pm_us_event_markets(mock_nhl_ev, "NHL", "ANA", "MTL")
        self.assertEqual(len(nhl_mkts), 4)
        self.assertEqual({m["market_type"] for m in nhl_mkts}, {"ML", "SPREAD", "TOTAL", "OT_PROP"})

        # Passive maker bid stays strictly below ask
        self.assertAlmostEqual(_compute_maker_bid(0.42, 0.45, tick=0.01), 0.44, places=4)
        self.assertAlmostEqual(_compute_maker_bid(0.44, 0.45, tick=0.01), 0.44, places=4)

        # Multi-ledger diagnosis aggregates across sports and reports Maker vs Taker PnL + OT_PROP
        with tempfile.TemporaryDirectory() as tmpdir:
            l1 = Path(tmpdir) / "nfl_paper_ledger.jsonl"
            l2 = Path(tmpdir) / "nhl_paper_ledger.jsonl"
            l1.write_text(
                '{"trade_id":"nfl1","sport":"NFL","model_version":"nfl_v1","market_type":"ML","confidence_tier":"A (Solid)",'
                '"status":"WON","paper_stake_usd":20.0,"paper_pnl_usd":18.5,"maker_paper_pnl_usd":20.0,'
                '"blended_prob":0.55,"actual_outcome":1,"brier":0.2025,"clv_cents":1.8}\n',
                encoding="utf-8",
            )
            l2.write_text(
                '{"trade_id":"nhl1","sport":"NHL","model_version":"nhl_v1","market_type":"OT_PROP","confidence_tier":"A+ (Strong)",'
                '"status":"LOST","paper_stake_usd":10.0,"paper_pnl_usd":-10.0,"maker_paper_pnl_usd":-10.0,'
                '"blended_prob":0.28,"actual_outcome":0,"brier":0.0784,"clv_cents":0.5}\n',
                encoding="utf-8",
            )
            diag = diagnose_paper_ledger([l1, l2])
            self.assertIn("By Sport:", diag)
            self.assertIn("OT_PROP", diag)
            self.assertIn("Maker=$", diag)

    def test_nfl_overrides_and_player_props_engine(self) -> None:
        # 1. Injury/weather override JSON loads and matches by slug or AWAY@HOME
        ov_path = Path(__file__).resolve().parents[1] / "configs" / "overrides" / "nfl_2026_12_10.json"
        ovs = load_game_overrides(ov_path)
        hit = _match_game_override(ovs, "nfl-min-ne-2026-12-10", "MIN", "NE")
        self.assertIsNotNone(hit)
        self.assertLess(float(hit["home_score_adj_pts"]), 0.0)

        # 2. Player name normalization strips suffixes & punctuation
        self.assertEqual(normalize_player_name("Aaron Jones Sr."), "aaron jones")
        self.assertEqual(normalize_player_name("T.J. Hockenson"), "tj hockenson")

        # 3. Parse Polymarket US NFL player props + detect inverted rung pricing
        mock_ev = {
            "slug": "nfl-min-ne-2026-12-10",
            "title": "MIN Vikings vs. NE Patriots",
            "startTime": "2026-12-11T01:15:00Z",
            "markets": [
                {
                    "slug": "astatc-nfl-min-ne-2026-12-10-recyd-thoc-gte40",
                    "sportsMarketType": "football_player_receiving_yards",
                    "status": "MARKET_STATUS_OPEN",
                    "line": 40,
                    "question": "Will T.J. Hockenson record 40+ receiving yards?",
                    "bestBidQuote": {"value": "0.50"},
                    "bestAskQuote": {"value": "0.51"},
                },
                {
                    "slug": "astatc-nfl-min-ne-2026-12-10-recyd-thoc-gte50",
                    "sportsMarketType": "football_player_receiving_yards",
                    "status": "MARKET_STATUS_OPEN",
                    "line": 50,
                    "question": "Will T.J. Hockenson record 50+ receiving yards?",
                    "bestBidQuote": {"value": "0.52"},
                    "bestAskQuote": {"value": "0.54"},  # Deliberately inverted: 50+ priced higher than 40+
                },
                {
                    "slug": "astatc-nfl-min-ne-2026-12-10-int-tomdev-gte1",
                    "sportsMarketType": "football_player_interceptions_thrown",
                    "status": "MARKET_STATUS_OPEN",
                    "line": 1,
                    "question": "Will Tommy DeVito throw 1+ interceptions?",
                    "bestBidQuote": {"value": "0.56"},
                    "bestAskQuote": {"value": "0.57"},
                },
                {
                    "slug": "astatc-nfl-min-ne-2026-12-10-td-rhaste-gte1",
                    "sportsMarketType": "football_player_touchdowns",
                    "status": "MARKET_STATUS_OPEN",
                    "line": 1,
                    "question": "Will Rhamondre Stevenson record 1+ touchdowns?",
                    "bestBidQuote": {"value": "0.44"},
                    "bestAskQuote": {"value": "0.45"},
                },
            ],
        }
        parsed = parse_pm_us_nfl_player_props(mock_ev, "MIN", "NE")
        self.assertEqual(len(parsed), 4)
        self.assertEqual({p["prop_type"] for p in parsed}, {"REC_YDS", "INT", "ANYTIME_TD"})
        invs = detect_inverted_prop_rungs(parsed)
        self.assertEqual(len(invs), 1)
        self.assertAlmostEqual(invs[0]["saving_cents"], 3.0, places=1)

        # 4. Parametric distribution projection (Zero-inflated Gamma yardage + NegBin/Poisson counts)
        p_df = pd.DataFrame(
            {
                "season": [2026] * 5,
                "week": [9, 10, 11, 12, 13],
                "team": ["MIN"] * 5,
                "opponent_team": ["BUF", "GB", "SF", "ATL", "CAR"],
                "receiving_yards": [33.0, 42.0, 55.0, 73.0, 68.0],
                "receptions": [4.0, 4.0, 6.0, 5.0, 4.0],
                "passing_yards": [0.0] * 5,
                "passing_tds": [0.0] * 5,
                "interceptions": [0.0] * 5,
                "rushing_yards": [0.0] * 5,
                "anytime_tds": [0.0, 0.0, 0.0, 1.0, 0.0],
                "scrimmage_yards": [33.0, 42.0, 55.0, 73.0, 68.0],
            }
        )
        proj_yds = project_player_prop_prob(p_df, "receiving_yards", "yardage", line=50.0, opp_multiplier=1.05)
        self.assertIsNotNone(proj_yds)
        self.assertTrue(0.45 < proj_yds["prob_yes"] < 0.85)

        proj_rec = project_player_prop_prob(p_df, "receptions", "count", line=4.0, opp_multiplier=1.0)
        self.assertIsNotNone(proj_rec)
        self.assertGreater(proj_rec["prob_yes"], 0.55)

        mults = compute_opponent_defense_multipliers(p_df)
        self.assertIn(("CAR", "receiving_yards"), mults)

        # 5. Diagnose props ledger
        with tempfile.TemporaryDirectory() as tmpdir:
            lp = Path(tmpdir) / "props.jsonl"
            lp.write_text(
                '{"trade_id":"p1","market_type":"REC_YDS","side":"YES","confidence_tier":"A (Solid)",'
                '"status":"WON","paper_stake_usd":15.0,"paper_pnl_usd":20.0,"maker_paper_pnl_usd":22.0,'
                '"blended_prob":0.45,"actual_outcome":1,"brier":0.3025,"clv_cents":2.0}\n',
                encoding="utf-8",
            )
            diag = diagnose_props_ledger(lp)
            self.assertIn("REC_YDS", diag)
            self.assertIn("By Side (YES vs NO):", diag)

    def test_pm_us_human_trade_helper_with_fake_client(self) -> None:
        from decimal import Decimal
        import os

        # 1. Balance-based unit sizing & NO->YES exact Decimal conversion
        lad = compute_unit_ladder(500.0, unit_pct=1.0)
        self.assertEqual(lad["one_unit_usd"], 5.0)
        self.assertEqual(lad["max_single_bet_usd"], 10.0)
        self.assertEqual(lad["max_slate_exposure_usd"], 500.0)

        sz_taker = size_contracts_for_units(500.0, units=1.0, price_paid=0.50, unit_pct=1.0, post_only=False)
        sz_maker = size_contracts_for_units(500.0, units=1.0, price_paid=0.50, unit_pct=1.0, post_only=True)
        self.assertEqual(sz_maker["contracts"], 10)
        self.assertEqual(sz_maker["max_gross_fee"], 0.0)
        self.assertLessEqual(sz_taker["contracts"], 10)
        self.assertGreater(sz_taker["max_gross_fee"], 0.0)

        paid, yes_px = convert_price_to_yes_decimal("NO", "0.56")
        self.assertEqual(paid, Decimal("0.56"))
        self.assertEqual(yes_px, Decimal("0.44"))
        with self.assertRaises(ValueError):
            validate_tick_and_range(Decimal("0.423"), Decimal("0.01"))
        with self.assertRaises(ValueError):
            validate_tick_and_range(Decimal("1.00"), Decimal("0.01"))

        # 2. FakeClient (zero network, zero keys) enforcing all Workflow c & d safety rules
        class _FakeMarkets:
            def retrieve_by_slug(self, slug: str):
                return {
                    "market": {
                        "slug": slug,
                        "title": "MIN -4.5",
                        "question": "Will MIN cover -4.5?",
                        "status": "MARKET_STATUS_OPEN",
                        "orderPriceMinTickSize": 0.01,
                        "minimumTradeQty": 1,
                    }
                }

            def bbo(self, slug: str):
                return {"marketData": {"bestBid": {"value": "0.49"}, "bestAsk": {"value": "0.50"}}}

        class _FakeAccount:
            def balances(self):
                return {"balances": [{"currentBalance": 500.0, "buyingPower": 500.0, "openOrders": 0.0, "unsettledFunds": 0.0, "pendingWithdrawals": []}]}

        class _FakePortfolio:
            def positions(self, params=None):
                return {"positions": {"asc-nfl-min-ne-2026-12-10-neg-4pt5": {"netPositionDecimal": "3"}}, "eof": True}

            def activities(self, params=None):
                return {"activities": [], "eof": True}

        class _FakeOrders:
            def __init__(self):
                self.create_calls = 0

            def list(self, params=None):
                return {"orders": []}

            def preview(self, body):
                return {"order": {"state": "ORDER_STATE_PREVIEW", "marketSlug": body["request"]["marketSlug"]}}

            def create(self, payload):
                self.create_calls += 1
                return {"id": "fake-ord-123"}

            def retrieve(self, oid):
                return {"order": {"id": oid, "state": "ORDER_STATE_FILLED", "cumQuantity": 9, "leavesQuantity": 0, "avgPx": {"value": "0.50"}}}

        class _FakeClient:
            def __init__(self):
                self.markets = _FakeMarkets()
                self.account = _FakeAccount()
                self.portfolio = _FakePortfolio()
                self.orders = _FakeOrders()

        fc = _FakeClient()
        snap = read_account_snapshot(fc, unit_pct=1.0)
        self.assertIn("Buying Power    : $500.00", format_account_report(snap))

        with tempfile.TemporaryDirectory() as tmpdir:
            audit_p = Path(tmpdir) / "audit.jsonl"

            # Preview YES buy sized automatically via 1.0u of $500 balance
            prev = prepare_and_preview_order(
                fc,
                market_slug="asc-nfl-min-ne-2026-12-10-neg-4pt5",
                side="YES",
                action="BUY",
                price_paid_str="0.50",
                units=1.0,
                unit_pct=1.0,
                tif_code="IOC",
                manual_indicator="MANUAL",
                audit_path=audit_p,
            )
            self.assertEqual(prev["order_payload"]["intent"], "ORDER_INTENT_BUY_LONG")
            self.assertEqual(prev["order_payload"]["price"]["value"], "0.50")
            self.assertIn("ORDER PREVIEW TABLE", format_preview_table(prev))

            # Preview NO buy at 0.51 -> sends YES price.value = 0.49 with BUY_SHORT
            prev_no = prepare_and_preview_order(
                fc,
                market_slug="asc-nfl-min-ne-2026-12-10-neg-4pt5",
                side="NO",
                action="BUY",
                price_paid_str="0.51",
                quantity=5,
                tif_code="IOC",
                manual_indicator="MANUAL",
                audit_path=audit_p,
            )
            self.assertEqual(prev_no["order_payload"]["intent"], "ORDER_INTENT_BUY_SHORT")
            self.assertEqual(prev_no["order_payload"]["price"]["value"], "0.49")

            # BBO sanity check rejects obvious YES/NO mix-up (YES buy at 0.80 when bestAsk is 0.50)
            with self.assertRaises(ValueError):
                prepare_and_preview_order(
                    fc, "asc-nfl-min-ne-2026-12-10-neg-4pt5", "YES", "BUY", "0.80", quantity=2, manual_indicator="MANUAL", audit_path=audit_p
                )

            # Sell cap blocks selling 10 YES when only 3 YES are held
            with self.assertRaises(ValueError):
                prepare_and_preview_order(
                    fc, "asc-nfl-min-ne-2026-12-10-neg-4pt5", "YES", "SELL", "0.49", quantity=10, manual_indicator="MANUAL", audit_path=audit_p
                )

            # Dry-run gateway NEVER calls create() when POLYMARKET_LIVE_TRADING is unset
            os.environ.pop("POLYMARKET_LIVE_TRADING", None)
            dry = execute_single_order_gateway(fc, prev, confirm_live=True, audit_path=audit_p)
            self.assertEqual(dry["mode"], "DRY_RUN")
            self.assertFalse(dry["submitted"])
            self.assertEqual(fc.orders.create_calls, 0)

            # Status & reconcile read helpers work cleanly
            st = retrieve_order_status(fc, "fake-ord-123", audit_path=audit_p)
            self.assertEqual(st["state"], "ORDER_STATE_FILLED")
            rec = reconcile_market_orders(fc, "asc-nfl-min-ne-2026-12-10-neg-4pt5")
            self.assertEqual(rec["open_orders"], [])

    def test_pm_us_threshold_bot_with_fake_client(self) -> None:
        from datetime import datetime, timezone
        from decimal import Decimal
        import os

        if DEFAULT_BOT_CONFIG.exists():
            disk_cfg = load_bot_config(DEFAULT_BOT_CONFIG)
            self.assertEqual(disk_cfg["execution"]["manual_order_indicator"], "MANUAL_ORDER_INDICATOR_AUTOMATIC")
            self.assertEqual(disk_cfg["execution"]["tif"], "TIME_IN_FORCE_IMMEDIATE_OR_CANCEL")
            self.assertGreaterEqual(len(disk_cfg["markets"]), 1)

        cfg = {
            "execution": {
                "order_type": "ORDER_TYPE_LIMIT",
                "tif": "TIME_IN_FORCE_IMMEDIATE_OR_CANCEL",
                "manual_order_indicator": "MANUAL_ORDER_INDICATOR_AUTOMATIC",
                "max_usd_per_order": 16.50,
                "max_orders_per_run": 4,
                "max_total_exposure_usd": 66.00,
                "min_price": 0.05,
                "max_price": 0.90,
                "max_spread": 0.03,
                "min_book_depth_usd": 200.0,
                "bbo_sanity_max_ticks": 2,
                "poll_interval_seconds": 30,
                "min_order_interval_seconds": 60,
                "taker_fee_theta": 0.0695,
            },
            "markets": [
                {"slug": "astatc-nfl-min-ne-2026-12-10-int-tomdev-gte1", "side": "YES", "action": "BUY", "trigger_max_price": 0.57, "max_contracts": 25},
                {"slug": "astatc-nfl-min-ne-2026-12-10-int-kircou-gte1", "side": "YES", "action": "BUY", "trigger_max_price": 0.55, "max_contracts": 25},
                {"slug": "astatc-nfl-min-ne-2026-12-10-recyd-thoc-gte50", "side": "YES", "action": "BUY", "trigger_max_price": 0.37, "max_contracts": 40},
                {"slug": "astatc-nfl-min-ne-2026-12-10-rec-jusjef-gte7", "side": "YES", "action": "BUY", "trigger_max_price": 0.59, "max_contracts": 25},
            ],
        }

        # Thursday 6-8 AM ET maintenance check (2026-12-10 is Thursday; 12:00 UTC = 7:00 AM EST)
        self.assertTrue(is_thursday_maintenance_window(datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)))
        self.assertFalse(is_thursday_maintenance_window(datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc)))

        class _FakeBotMarkets:
            def __init__(self, asks: dict[str, str]):
                self.asks = asks

            def retrieve_by_slug(self, slug: str):
                return {"market": {"slug": slug, "status": "MARKET_STATUS_OPEN", "orderPriceMinTickSize": 0.01, "minimumTradeQty": 0.01}}

            def bbo(self, slug: str):
                ask = Decimal(self.asks[slug])
                bid = ask - Decimal("0.01")
                return {"marketData": {"bestBid": {"value": f"{bid:.2f}"}, "bestAsk": {"value": f"{ask:.2f}"}}}

            def book(self, slug: str):
                ask = self.asks[slug]
                return {"marketData": {"offers": [{"px": {"value": ask}, "qty": "2000"}], "bids": [{"px": {"value": "0.35"}, "qty": "2000"}]}}

        class _FakeBotOrders:
            def __init__(self, fail_create: bool = False):
                self.preview_calls = 0
                self.create_calls = 0
                self.canceled: list[tuple[str, dict]] = []
                self.fail_create = fail_create

            def list(self, params=None):
                return {"orders": []}

            def preview(self, body):
                self.preview_calls += 1
                return {"order": {"state": "ORDER_STATE_PREVIEW"}}

            def create(self, payload):
                self.create_calls += 1
                if self.fail_create:
                    raise TimeoutError("simulated timeout")
                return {"id": f"bot-ord-{self.create_calls}"}

            def cancel(self, oid: str, body: dict):
                self.canceled.append((oid, body))
                return {}

        class _FakeBotPortfolio:
            def positions(self, params=None):
                return {"positions": {}, "eof": True}

        class _FakeBotClient:
            def __init__(self, asks: dict[str, str], fail_create: bool = False):
                self.markets = _FakeBotMarkets(asks)
                self.orders = _FakeBotOrders(fail_create=fail_create)
                self.portfolio = _FakeBotPortfolio()

        asks = {
            "astatc-nfl-min-ne-2026-12-10-int-tomdev-gte1": "0.58",    # Above 0.57 trigger -> NO_TRIGGER
            "astatc-nfl-min-ne-2026-12-10-int-kircou-gte1": "0.55",    # At 0.55 trigger -> WOULD SEND
            "astatc-nfl-min-ne-2026-12-10-recyd-thoc-gte50": "0.37",   # At 0.37 trigger -> WOULD SEND
            "astatc-nfl-min-ne-2026-12-10-rec-jusjef-gte7": "0.60",    # Above 0.59 trigger -> NO_TRIGGER
        }

        # 1. Dry-run by default: zero create() or preview() calls
        with tempfile.TemporaryDirectory() as tmpdir:
            st = PersistentBotState(Path(tmpdir))
            fc = _FakeBotClient(asks)
            gw = OrderGateway(fc, cfg, st, clock_fn=lambda: 1_000_000.0)
            os.environ.pop("POLYMARKET_LIVE_TRADING", None)
            out = run_bot_cycle(fc, gw, cfg)
            statuses = {r["slug"]: r["status"] for r in out}
            self.assertEqual(statuses["astatc-nfl-min-ne-2026-12-10-int-tomdev-gte1"], "NO_TRIGGER")
            self.assertEqual(statuses["astatc-nfl-min-ne-2026-12-10-int-kircou-gte1"], "DRY_RUN_WOULD_SEND")
            self.assertEqual(statuses["astatc-nfl-min-ne-2026-12-10-recyd-thoc-gte50"], "DRY_RUN_WOULD_SEND")
            self.assertEqual(fc.orders.create_calls, 0)
            self.assertEqual(fc.orders.preview_calls, 0)

            # Corrupt spend_state.json MUST raise RuntimeError (never reset to $0!)
            st.state_file.write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                st.load()

        # 2. Fake-client live path: preview -> persisted spend cap -> pacing throttle -> kill-switch cancel own orders only
        with tempfile.TemporaryDirectory() as tmpdir:
            st = PersistentBotState(Path(tmpdir))
            fc = _FakeBotClient(asks)
            now_t = [2_000_000.0]
            gw = OrderGateway(fc, cfg, st, clock_fn=lambda: now_t[0])
            old_live = os.environ.get("POLYMARKET_LIVE_TRADING")
            os.environ["POLYMARKET_LIVE_TRADING"] = "1"
            try:
                reconcile_on_startup(fc, cfg, st)
                out = run_bot_cycle(fc, gw, cfg)
                # First eligible order (Cousins 0.55) sends; second eligible (Hockenson 0.37) is THROTTLED (<60s)
                statuses = {r["slug"]: r["status"] for r in out}
                self.assertEqual(statuses["astatc-nfl-min-ne-2026-12-10-int-kircou-gte1"], "LIVE_SUBMITTED")
                self.assertEqual(statuses["astatc-nfl-min-ne-2026-12-10-recyd-thoc-gte50"], "THROTTLED")
                self.assertEqual(fc.orders.preview_calls, 1)
                self.assertEqual(fc.orders.create_calls, 1)
                saved = st.load()
                self.assertGreater(Decimal(saved["total_spent_usd"]), Decimal("0.00"))
                self.assertLessEqual(Decimal(saved["total_spent_usd"]), Decimal("16.50"))

                # Kill switch cancels ONLY the bot's own recorded order ID with its marketSlug
                st.trip_kill_switch("manual test stop")
                out2 = run_bot_cycle(fc, gw, cfg)
                self.assertEqual(out2[0]["status"], "STOPPED")
                self.assertEqual(len(fc.orders.canceled), 1)
                self.assertEqual(fc.orders.canceled[0][0], "bot-ord-1")
                self.assertEqual(fc.orders.canceled[0][1]["marketSlug"], "astatc-nfl-min-ne-2026-12-10-int-kircou-gte1")
            finally:
                if old_live is None:
                    os.environ.pop("POLYMARKET_LIVE_TRADING", None)
                else:
                    os.environ["POLYMARKET_LIVE_TRADING"] = old_live

        # 3. Order create timeout/error writes STOP file and exits WITHOUT retrying
        with tempfile.TemporaryDirectory() as tmpdir:
            st = PersistentBotState(Path(tmpdir))
            fc_err = _FakeBotClient(asks, fail_create=True)
            gw_err = OrderGateway(fc_err, cfg, st, clock_fn=lambda: 3_000_000.0)
            old_live = os.environ.get("POLYMARKET_LIVE_TRADING")
            os.environ["POLYMARKET_LIVE_TRADING"] = "1"
            try:
                with self.assertRaises(RuntimeError):
                    run_bot_cycle(fc_err, gw_err, cfg)
                self.assertTrue(st.is_stopped())
                self.assertEqual(fc_err.orders.create_calls, 1)  # Never retried!
                # Spend was reserved BEFORE create() and NOT lowered on error
                self.assertGreater(Decimal(st.load()["total_spent_usd"]), Decimal("0.00"))
            finally:
                if old_live is None:
                    os.environ.pop("POLYMARKET_LIVE_TRADING", None)
                else:
                    os.environ["POLYMARKET_LIVE_TRADING"] = old_live

    def test_pm_us_full_balance_game_and_slate_allocator(self) -> None:
        sample_plays = [
            {"market_slug": "g1-m1", "event_slug": "g1", "sport": "NFL_PROPS", "selection": "Play A+1", "side": "YES", "price_paid": 0.40, "blended_prob": 0.48, "fee_adj_ev_pct": 12.0, "confidence_tier": "A+ (Strong)", "tick": 0.01, "min_qty": 0.01},
            {"market_slug": "g1-m2", "event_slug": "g1", "sport": "NFL_PROPS", "selection": "Play A+2", "side": "NO", "price_paid": 0.55, "blended_prob": 0.62, "fee_adj_ev_pct": 8.0, "confidence_tier": "A+ (Strong)", "tick": 0.01, "min_qty": 0.01},
            {"market_slug": "g1-m3", "event_slug": "g1", "sport": "NFL_PROPS", "selection": "Play A1", "side": "YES", "price_paid": 0.50, "blended_prob": 0.55, "fee_adj_ev_pct": 5.0, "confidence_tier": "A (Solid)", "tick": 0.01, "min_qty": 0.01},
            {"market_slug": "g1-m4", "event_slug": "g1", "sport": "NFL_PROPS", "selection": "Play B1", "side": "YES", "price_paid": 0.60, "blended_prob": 0.64, "fee_adj_ev_pct": 3.0, "confidence_tier": "B (Lean)", "tick": 0.01, "min_qty": 0.01},
            {"market_slug": "g1-inj", "event_slug": "g1", "sport": "NFL_PROPS", "selection": "Blocked Inj", "side": "YES", "price_paid": 0.30, "blended_prob": 0.50, "fee_adj_ev_pct": 25.0, "confidence_tier": "CHECK INJURY", "tick": 0.01, "min_qty": 0.01},
            {"market_slug": "g2-m1", "event_slug": "g2", "sport": "NBA", "selection": "NBA Play 1", "side": "NO", "price_paid": 0.45, "blended_prob": 0.50, "fee_adj_ev_pct": 6.5, "confidence_tier": "A+ (Strong)", "tick": 0.01, "min_qty": 0.01},
            {"market_slug": "g3-m1", "event_slug": "g3", "sport": "NHL", "selection": "NHL Play 1", "side": "NO", "price_paid": 0.62, "blended_prob": 0.67, "fee_adj_ev_pct": 4.2, "confidence_tier": "A (Solid)", "tick": 0.01, "min_qty": 0.01},
            {"market_slug": "g4-m1", "event_slug": "g4", "sport": "NBA", "selection": "NBA Play 2", "side": "NO", "price_paid": 0.52, "blended_prob": 0.56, "fee_adj_ev_pct": 3.8, "confidence_tier": "A (Solid)", "tick": 0.01, "min_qty": 0.01},
        ]

        # 1. Single-game mode deploys ~95-100% of $600 across g1 plays, blocks CHECK INJURY, and enforces $50+ floor
        g1_only = [p for p in sample_plays if p["event_slug"] == "g1"]
        alloc_game = allocate_budget_across_plays(g1_only, total_budget_usd=600.0, mode="game")
        self.assertGreaterEqual(len(alloc_game), 3)
        self.assertTrue(all(m["max_usd_per_order"] >= 49.0 for m in alloc_game))
        self.assertTrue(all(m["slug"] != "g1-inj" for m in alloc_game))
        tot_game = sum(m["max_usd_per_order"] for m in alloc_game)
        self.assertGreater(tot_game, 575.0)
        self.assertLessEqual(tot_game, 600.5)
        self.assertGreater(alloc_game[0]["max_usd_per_order"], alloc_game[-1]["max_usd_per_order"])

        # 2. Slate mode enforces max 30% per game diversification and $50+ per play
        alloc_slate = allocate_budget_across_plays(sample_plays, total_budget_usd=600.0, mode="slate")
        self.assertTrue(all(m["max_usd_per_order"] >= 49.0 for m in alloc_slate))
        g1_sum = sum(m["max_usd_per_order"] for m in alloc_slate if m["event_slug"] == "g1")
        self.assertLessEqual(g1_sum, 182.0)  # <= 30% of $600
        cfg = build_watchlist_config(alloc_slate, total_budget_usd=600.0, mode="slate")
        self.assertEqual(cfg["execution"]["manual_order_indicator"], "MANUAL_ORDER_INDICATOR_AUTOMATIC")
        self.assertEqual(len(cfg["markets"]), len(alloc_slate))
        self.assertIn("AUTO-EV BUDGET ALLOCATION", format_allocation_table(alloc_slate, 600.0, "slate"))

    def test_dashboard_and_readonly_24x7_daemon(self) -> None:
        from datetime import datetime, timezone

        # 1. Verify dashboard payload aggregates ledgers, equity curves, configs & tuning hints
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            ldg_dir = td / "paper_trades"
            rep_dir = td / "reports"
            bot_dir = td / "bot_state"
            ldg_dir.mkdir(parents=True)
            rep_dir.mkdir(parents=True)
            bot_dir.mkdir(parents=True)

            (ldg_dir / "ncaab_paper_ledger.jsonl").write_text(
                '{"trade_id":"a1","sport":"NCAAB","model_version":"ncaab_v3","market_type":"ML","selection":"TeamA ML","confidence_tier":"A+ (Strong)","status":"WON","event_date":"2026-12-09","snapshot_utc":"2026-12-09T15:00:00Z","price_paid":0.50,"effective_cost":0.517,"raw_model_prob":0.62,"market_mid_prob":0.50,"blended_prob":0.56,"fee_adj_ev_pct":8.3,"maker_ev_pct":14.0,"actual_outcome":1,"paper_stake_usd":20.0,"paper_pnl_usd":18.5,"maker_paper_pnl_usd":20.0,"brier":0.1936,"log_loss":0.5798,"clv_cents":2.1}\n'
                '{"trade_id":"a2","sport":"NCAAB","model_version":"ncaab_v3","market_type":"TOTAL","selection":"Over 145.5","confidence_tier":"CHECK INJURY","status":"LOST","event_date":"2026-12-09","snapshot_utc":"2026-12-09T16:00:00Z","price_paid":0.48,"effective_cost":0.497,"raw_model_prob":0.66,"market_mid_prob":0.48,"blended_prob":0.55,"fee_adj_ev_pct":10.6,"maker_ev_pct":16.0,"actual_outcome":0,"paper_stake_usd":10.0,"paper_pnl_usd":-10.0,"maker_paper_pnl_usd":-10.0,"brier":0.3025,"log_loss":0.7985,"clv_cents":-1.5}\n',
                encoding="utf-8",
            )
            payload = build_dashboard_payload(
                ledger_dir=ldg_dir,
                reports_dir=rep_dir,
                bot_state_dir=bot_dir,
            )
            self.assertEqual(payload["overall"]["settled"], 2)
            self.assertAlmostEqual(payload["clean_tiers"]["taker_pnl_usd"], 18.5, places=2)
            self.assertAlmostEqual(payload["clean_tiers"]["avg_ev_pct"], 8.3, places=1)
            self.assertGreater(payload["clean_tiers"]["units_net"], 0.0)
            self.assertIn("learning", payload)
            self.assertEqual(len(payload["equity_curve"]), 2)
            self.assertTrue(len(payload["recommendations"]) >= 1)
            self.assertIn("Live Sizing Simulator", DASHBOARD_HTML)

            rep_path = save_daily_health_report(reports_dir=rep_dir)
            self.assertTrue(rep_path.exists())
            static_html = export_static_dashboard(
                output_path=td / "docs" / "index.html",
                ledger_dir=ldg_dir,
                reports_dir=rep_dir,
                bot_state_dir=bot_dir,
            )
            self.assertTrue(static_html.exists())
            self.assertIn("window.__STATIC_OVERVIEW__", static_html.read_text(encoding="utf-8"))

        # 2. Verify 24/7 read-only scheduler respects Thursday maintenance and ET slots
        # Thursday 7:00 AM EST (12:00 UTC) -> maintenance window -> zero jobs
        self.assertEqual(decide_due_jobs({}, datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)), [])
        # Friday 12:35 PM EST (17:35 UTC) -> morning_grade + 1230 snapshot + clv_capture
        due = decide_due_jobs({}, datetime(2026, 12, 11, 17, 35, tzinfo=timezone.utc))
        self.assertIn("morning_grade", due)
        self.assertIn("snapshot:2026-12-11_1230", due)
        self.assertIn("clv_capture", due)

    def test_ncaab_v5_config_and_tempo_free_features(self) -> None:
        cfg_path = DEFAULT_SPORT_CONFIGS["NCAAB"]
        self.assertEqual(cfg_path.name, "ncaab_v10.json")
        cfg = load_model_config(cfg_path)
        self.assertEqual(cfg["model_version"], "ncaab_v10")
        self.assertEqual(cfg["sport"], "NCAAB")
        self.assertAlmostEqual(float(cfg["paper_trading"]["market_blend_weight"]), 0.14, places=4)
        self.assertGreaterEqual(float(cfg["ensemble"]["mc_blend_weight"]), 0.30)

        sample = pd.DataFrame(
            [
                {
                    "home_ortg_ewma": 116.0,
                    "away_drtg_ewma": 102.0,
                    "away_ortg_ewma": 104.0,
                    "home_drtg_ewma": 98.0,
                    "ortg_ridge_net_diff": 12.0,
                    "cur_ortg_ridge_net_diff": 15.0,
                    "efg_ridge_net_diff": 4.0,
                    "tov_ridge_net_diff": 2.0,
                    "orb_ridge_net_diff": 3.0,
                    "ftr_ridge_net_diff": 4.0,
                    "home_pace_ewma": 72.0,
                    "away_pace_ewma": 68.0,
                    "home_tov_pct_ewma": 14.5,
                    "away_tov_pct_ewma": 18.5,
                    "home_orb_pct_ewma": 34.0,
                    "away_orb_pct_ewma": 26.0,
                    "home_ftr_ewma": 0.36,
                    "away_ftr_ewma": 0.28,
                }
            ]
        )
        derived = derive_sport_features(sample, "NCAAB")
        for col in (
            "ortg_vs_drtg_edge_home",
            "adj_net_pace_margin_home",
            "cur_adj_net_pace_margin_home",
            "four_factors_ridge_composite",
            "tov_matchup_edge_home",
            "orb_ftr_edge_home",
        ):
            self.assertIn(col, derived.columns)
            self.assertIn(col, cfg["features"])
        self.assertAlmostEqual(float(derived.loc[0, "ortg_vs_drtg_edge_home"]), 8.0, places=4)
        self.assertAlmostEqual(float(derived.loc[0, "adj_net_pace_margin_home"]), 8.4, places=4)
        self.assertAlmostEqual(float(derived.loc[0, "cur_adj_net_pace_margin_home"]), 10.5, places=4)
        self.assertAlmostEqual(float(derived.loc[0, "four_factors_ridge_composite"]), 3.3, places=4)
        self.assertAlmostEqual(float(derived.loc[0, "tov_matchup_edge_home"]), 4.0, places=4)
        self.assertAlmostEqual(float(derived.loc[0, "orb_ftr_edge_home"]), 4.8, places=4)

    def test_kenpom_csv_and_sharp_consensus_anchor(self) -> None:
        # 1. Verify KenPom CSV parsing (seed stripping + alias headers + tempo-free projection)
        with tempfile.TemporaryDirectory() as tmpdir:
            kp_csv = Path(tmpdir) / "kenpom_ratings.csv"
            kp_csv.write_text(
                "Team,NetRtg,ORtg,DRtg,AdjT,Luck,SOS\n"
                "Duke 1,+28.5,124.5,96.0,69.5,+0.012,+10.4\n"
                "North Carolina 4,+16.0,117.0,101.0,71.5,-0.020,+9.8\n",
                encoding="utf-8",
            )
            kp = load_optional_kenpom_csv(kp_csv, known_teams=["Duke", "North Carolina"])
            self.assertIn("Duke", kp)
            self.assertIn("North Carolina", kp)
            proj = project_kenpom_matchup(kp["Duke"], kp["North Carolina"], neutral_site=False, venue_hca_pts=4.0)
            self.assertIsNotNone(proj)
            assert proj is not None
            self.assertGreater(proj["kp_margin_home"], 10.0)
            self.assertGreater(proj["kp_prob_home"], 0.80)

        # 2. Verify Sharp Consensus devigging & Polymarket US YES=Away / NO=Home lookup
        mock_events = [
            {
                "home_team": "Duke Blue Devils",
                "away_team": "North Carolina Tar Heels",
                "commence_time": "2026-12-14T23:00:00Z",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "markets": [
                            {"key": "h2h", "outcomes": [{"name": "Duke Blue Devils", "price": -220}, {"name": "North Carolina Tar Heels", "price": 185}]},
                            {"key": "spreads", "outcomes": [{"name": "Duke Blue Devils", "price": -105, "point": -5.5}, {"name": "North Carolina Tar Heels", "price": -105, "point": 5.5}]},
                            {"key": "totals", "outcomes": [{"name": "Over", "price": -108, "point": 151.5}, {"name": "Under", "price": -102, "point": 151.5}]},
                        ],
                    }
                ],
            }
        ]
        cmap = parse_sharp_consensus(mock_events, "NCAAB", known_ncaab_teams=["Duke", "North Carolina"])
        self.assertIn(("North Carolina", "Duke"), cmap)
        ml_away = lookup_sharp_market_prob(cmap, "North Carolina", "Duke", "ML", "YES", yes_is_home=False)
        ml_home = lookup_sharp_market_prob(cmap, "North Carolina", "Duke", "ML", "NO", yes_is_home=False)
        self.assertIsNotNone(ml_away)
        self.assertIsNotNone(ml_home)
        assert ml_away is not None and ml_home is not None
        self.assertTrue(ml_away["has_tier1"])
        self.assertAlmostEqual(ml_away["sharp_prob"] + ml_home["sharp_prob"], 1.0, places=4)
        self.assertGreater(ml_home["sharp_prob"], 0.64)

        sp_home_no = lookup_sharp_market_prob(cmap, "North Carolina", "Duke", "SPREAD", "NO", line=-5.5, yes_is_home=False)
        self.assertIsNotNone(sp_home_no)
        assert sp_home_no is not None
        self.assertAlmostEqual(sp_home_no["sharp_prob"], 0.50, places=2)

        tot_over = lookup_sharp_market_prob(cmap, "North Carolina", "Duke", "TOTAL", "YES", line=151.5, yes_is_home=False)
        self.assertIsNotNone(tot_over)
        assert tot_over is not None
        self.assertGreater(tot_over["sharp_prob"], 0.50)

    def test_best_value_combined_model_and_pinnacle(self) -> None:
        plays = [
            {
                "trade_id": "t_gold",
                "sport": "NHL",
                "model_version": "nhl_v1",
                "event_slug": "nhl-van-sj-2026-12-14",
                "event_date": "2026-12-14",
                "market_slug": "tsc-nhl-van-sj-2026-12-14-6pt5",
                "market_type": "TOTAL",
                "away_team": "VAN",
                "home_team": "SJS",
                "side": "NO",
                "selection": "Under 6.5 (NO)",
                "price_paid": 0.43,
                "maker_bid_price": 0.42,
                "market_mid_prob": 0.425,
                "raw_model_prob": 0.50,
                "sharp_prob": 0.47,
                "sharp_has_tier1": True,
                "spread_cents": 1.0,
                "top3_book_depth_usd": 15000.0,
                "confidence_tier": "A (Solid)",
                "status": "PENDING",
            },
            {
                "trade_id": "t_model_only",
                "sport": "NBA",
                "model_version": "nba_v1",
                "event_slug": "nba-tor-cha-2026-12-14",
                "event_date": "2026-12-14",
                "market_slug": "tsc-nba-tor-cha-2026-12-14-220pt5",
                "market_type": "TOTAL",
                "away_team": "TOR",
                "home_team": "CHA",
                "side": "YES",
                "selection": "Over 220.5 (YES)",
                "price_paid": 0.38,
                "maker_bid_price": 0.37,
                "market_mid_prob": 0.375,
                "raw_model_prob": 0.46,
                "blended_prob": 0.42,
                "spread_cents": 1.0,
                "top3_book_depth_usd": 2000.0,
                "confidence_tier": "A (Solid)",
                "status": "PENDING",
            },
            {
                "trade_id": "t_inj_trap",
                "sport": "NCAAB",
                "model_version": "ncaab_v5",
                "event_slug": "cbb-ncar-ncst-2026-12-15",
                "event_date": "2026-12-15",
                "market_slug": "aec-cbb-ncar-ncst-2026-12-15",
                "market_type": "ML",
                "away_team": "North Carolina",
                "home_team": "N.C. State",
                "side": "NO",
                "selection": "N.C. State ML (NO)",
                "price_paid": 0.49,
                "maker_bid_price": 0.48,
                "market_mid_prob": 0.485,
                "raw_model_prob": 0.80,
                "sharp_prob": 0.464,
                "sharp_has_tier1": True,
                "spread_cents": 1.0,
                "top3_book_depth_usd": 1000.0,
                "confidence_tier": "A (Solid)",
                "status": "PENDING",
            },
        ]
        s_gold = score_best_value_play(plays[0])
        s_inj = score_best_value_play(plays[2])
        self.assertEqual(s_gold["signal"], "GOLD: MODEL+SHARP")
        self.assertEqual(s_inj["signal"], "CHECK INJURY")
        self.assertEqual(s_inj["value_score"], 0.0)

        ranked = rank_best_value_bets(plays, balance_usd=500.0, sizing_mode="units", unit_pct=2.0)
        self.assertEqual(len(ranked), 2)  # Injured trap filtered out
        self.assertEqual(ranked[0]["trade_id"], "t_gold")  # GOLD outranks MODEL ONLY
        self.assertGreater(ranked[0]["stake_usd"], 0.0)
        ranked_slate = rank_best_value_bets(plays, balance_usd=500.0, sizing_mode="slate")
        self.assertEqual(len(ranked_slate), 2)
        self.assertGreater(ranked_slate[0]["est_contracts"], 0)
        txt = format_best_value_board(ranked, balance_usd=500.0)
        self.assertIn("GOLD: MODEL+SHARP", txt)
        self.assertIn("Model Plays", DASHBOARD_HTML)

    def test_dashboard_readonly_account_with_fake_client(self) -> None:
        from datetime import datetime, timezone
        from betting_analyst.dashboard import build_dashboard_payload, export_static_dashboard

        class _FakeAccount:
            def balances(self):
                return {"balances": [{"currentBalance": 1250.5, "buyingPower": 980.25, "openOrders": 50.0, "unsettledFunds": 220.25}]}

        class _FakePortfolio:
            def positions(self, params=None):
                return {
                    "positions": {
                        "asc-nba-ny-hou-2026-12-14-pos-4pt5": {"netPositionDecimal": "-25", "cost": {"value": "11.25"}},
                        "zero-closed-market": {"netPositionDecimal": "0"},
                    },
                    "eof": True,
                }

            def activities(self, params=None):
                return {
                    "activities": [
                        {
                            "type": "ACTIVITY_TYPE_TRADE",
                            "trade": {
                                "createTime": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                "price": {"value": "0.50"},
                                "qtyDecimal": "100",
                                "isAggressor": True,
                            },
                        },
                        {
                            "type": "ACTIVITY_TYPE_TRADE",
                            "trade": {
                                "createTime": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                "price": {"value": "0.40"},
                                "qtyDecimal": "50",
                                "isAggressor": False,
                            },
                        },
                    ],
                    "eof": True,
                }

        class _FakeOrders:
            def list(self):
                return {
                    "orders": [
                        {
                            "id": "ord-1",
                            "marketSlug": "asc-nba-ny-hou-2026-12-14-pos-4pt5",
                            "intent": "ORDER_INTENT_BUY_SHORT",
                            "price": {"value": "0.56"},
                            "quantity": 10,
                            "leavesQuantity": 10,
                            "state": "ORDER_STATE_NEW",
                        }
                    ]
                }

        class _FakeClient:
            account = _FakeAccount()
            portfolio = _FakePortfolio()
            orders = _FakeOrders()

        payload = build_dashboard_payload(include_account=True, account_client=_FakeClient())
        acct = payload["account"]
        self.assertTrue(acct["connected"])
        self.assertEqual(acct["buying_power"], 980.25)
        self.assertEqual(acct["taker_vol_30d"], 50.0)
        self.assertEqual(acct["maker_vol_30d"], 20.0)
        self.assertEqual(acct["est_app_tier"], "Tier 1 (0.11)")
        self.assertEqual(len(acct["positions"]), 1)
        self.assertEqual(acct["positions"][0]["side"], "NO")
        self.assertEqual(acct["positions"][0]["contracts"], 25.0)
        self.assertEqual(len(acct["open_orders"]), 1)
        self.assertIn("NFL (Games + Props)", DASHBOARD_HTML)
        self.assertIn("Parlay / Combo Builder", DASHBOARD_HTML)

        matched = [b for b in payload["best_value_bets"] if b.get("market_slug") == "asc-nba-ny-hou-2026-12-14-pos-4pt5"]
        if matched:
            self.assertIsNotNone(matched[0]["held_position"])
            self.assertTrue(matched[0]["has_open_order"])

        with tempfile.TemporaryDirectory() as td:
            out = export_static_dashboard(Path(td) / "static.html")
            html = out.read_text(encoding="utf-8")
            self.assertIn('"account": null', html)

    def test_nfl_props_v2_and_sharp_prop_consensus(self) -> None:
        import pandas as pd
        from betting_analyst.best_value import _load_all_pending_records
        from betting_analyst.pm_us_props import DEFAULT_PROPS_CONFIG, project_player_prop_prob
        from betting_analyst.sharp_consensus import lookup_sharp_player_prop_prob, parse_sharp_nfl_player_props

        # 1. Verify promoted props config loads cleanly alongside archived v2 configs
        self.assertIn(DEFAULT_PROPS_CONFIG.name, {"nfl_props_v2.json", "nfl_props_v3.json", "nfl_props_v4.json"})
        self.assertTrue((Path("configs/models/nfl_v2.json")).exists())

        # 2. Verify sportsbook player-prop devigging & Polymarket US line alignment
        mock_events = [
            {
                "id": "ev1",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "markets": [
                            {
                                "key": "player_reception_yds",
                                "outcomes": [
                                    {"name": "Over", "description": "DK Metcalf", "point": 59.5, "price": -115},
                                    {"name": "Under", "description": "DK Metcalf", "point": 59.5, "price": -105},
                                ],
                            },
                            {
                                "key": "player_anytime_td",
                                "outcomes": [
                                    {"name": "Yes", "description": "Jaylen Warren", "price": 120},
                                    {"name": "No", "description": "Jaylen Warren", "price": -150},
                                ],
                            },
                        ],
                    }
                ],
            }
        ]
        prop_map = parse_sharp_nfl_player_props(mock_events)
        yes_lu = lookup_sharp_player_prop_prob(prop_map, "DK Metcalf", "REC_YDS", 60.0, "YES")
        no_lu = lookup_sharp_player_prop_prob(prop_map, "DK Metcalf", "REC_YDS", 60.0, "NO")
        self.assertIsNotNone(yes_lu)
        self.assertTrue(yes_lu["has_tier1"])
        self.assertAlmostEqual(yes_lu["sharp_prob"] + no_lu["sharp_prob"], 1.0, places=4)
        self.assertGreater(yes_lu["sharp_prob"], 0.50)

        td_lu = lookup_sharp_player_prop_prob(prop_map, "Jaylen Warren", "ANYTIME_TD", 1.0, "YES")
        self.assertIsNotNone(td_lu)
        self.assertTrue(0.35 < td_lu["sharp_prob"] < 0.50)

        # 3. Verify nfl_props_v2 tail damping, usage filter & game-environment scaling
        df_star = pd.DataFrame(
            {
                "season": [2026] * 5,
                "week": [1, 2, 3, 4, 5],
                "targets": [8, 9, 7, 10, 8],
                "carries": [0, 0, 0, 0, 0],
                "receiving_yards": [85.0, 92.0, 74.0, 110.0, 88.0],
            }
        )
        p_raw = project_player_prop_prob(df_star, "receiving_yards", "yardage", 50.0, proj_cfg={"tail_shrinkage_toward_half": 0.0})
        p_damped = project_player_prop_prob(df_star, "receiving_yards", "yardage", 50.0, proj_cfg={"tail_shrinkage_toward_half": 0.18})
        self.assertLess(p_damped["prob_yes"], p_raw["prob_yes"])

        df_backup = pd.DataFrame(
            {
                "season": [2026] * 5,
                "week": [1, 2, 3, 4, 5],
                "targets": [1, 0, 1, 1, 0],
                "carries": [0, 0, 0, 0, 0],
                "receiving_yards": [8.0, 0.0, 5.0, 6.0, 0.0],
            }
        )
        self.assertIsNone(project_player_prop_prob(df_backup, "receiving_yards", "yardage", 20.0, proj_cfg={"min_recent_usage": 2.5}))

        # 4. Verify --sports NFL automatically loads NFL_PROPS too
        nfl_recs = _load_all_pending_records(sports=["NFL"])
        sports_found = {r.get("sport") for r in nfl_recs}
        if nfl_recs:
            self.assertTrue(sports_found.issubset({"NFL", "NFL_PROPS"}))

    def test_pregame_intel_and_auto_anchors(self) -> None:
        """Verify auto pre-game overrides (weather, NBA/NFL injuries, NHL goalies), manual precedence, and BPI matching."""
        import json

        from betting_analyst.best_value import score_best_value_play
        from betting_analyst.ncaab_data import fetch_espn_ncaab_bpi_cached
        from betting_analyst.pregame_intel import build_auto_game_override

        # 1. NBA auto injury override + manual precedence
        nba_intel = {
            "nba_injuries": {
                "BOS": {"net_loss_pts": 4.5, "off_adj_pts": -2.92, "def_allow_pts": 1.58, "notes": "Jayson Tatum (Out, -4.5)"},
                "NYK": {"net_loss_pts": 1.0, "off_adj_pts": -0.65, "def_allow_pts": 0.35, "notes": "Josh Hart (Q, -1.0)"},
            }
        }
        ov_nba = build_auto_game_override("NBA", "NYK", "BOS", intel=nba_intel)
        self.assertLess(ov_nba["home_score_adj_pts"], -2.0)
        self.assertGreater(ov_nba["away_score_adj_pts"], 0.5)
        self.assertIn("Jayson Tatum", ov_nba["notes"])

        # Manual override takes precedence over auto value
        ov_manual = build_auto_game_override(
            "NBA", "NYK", "BOS", intel=nba_intel, manual_override={"home_score_adj_pts": -5.0, "notes": "Manual check"}
        )
        self.assertEqual(ov_manual["home_score_adj_pts"], -5.0)
        self.assertIn("Manual check", ov_manual["notes"])

        # 2. NHL goalie GSAx starter vs B2B backup
        nhl_intel = {
            "nhl_goalies": {
                "CAR": {
                    "starter": {"name": "Pyotr Kochetkov", "gsax_pg": 0.25},
                    "backup": {"name": "Brandon Bussi", "gsax_pg": 0.05},
                    "top_goalie_out": None,
                },
                "NYR": {
                    "starter": {"name": "Igor Shesterkin", "gsax_pg": 0.30},
                    "backup": {"name": "Jonathan Quick", "gsax_pg": -0.05},
                    "top_goalie_out": None,
                },
            }
        }
        ov_nhl = build_auto_game_override("NHL", "NYR", "CAR", home_rest=2.0, away_rest=1.0, intel=nhl_intel)
        # Rested healthy CAR starter is already priced into nhl_v4's home_goalie_gsax_pre (zero double-counting)
        self.assertNotIn("away_score_adj_pts", ov_nhl)
        # B2B NYR backup dropoff: 0.80 * (-0.05 - 0.30) = -0.28 -> +0.28 expected goals for home CAR
        self.assertAlmostEqual(ov_nhl["home_score_adj_pts"], 0.28, places=3)
        self.assertIn("B2B", ov_nhl["notes"])

        # Injured #1G case: baseline starter (+0.30) is out, healthy replacement is +0.05 -> delta -0.25 -> +0.25 opp goals
        nhl_inj_intel = {
            "nhl_goalies": {
                "CAR": {
                    "starter": {"name": "Brandon Bussi", "gsax_pg": 0.05},
                    "backup": {"name": "Third String", "gsax_pg": -0.10},
                    "top_goalie_out": "Pyotr Kochetkov",
                    "baseline_starter_gsax": 0.30,
                }
            }
        }
        ov_nhl_inj = build_auto_game_override("NHL", "NYR", "CAR", home_rest=2.0, away_rest=2.0, intel=nhl_inj_intel)
        self.assertAlmostEqual(ov_nhl_inj["away_score_adj_pts"], 0.25, places=3)
        self.assertIn("OUT", ov_nhl_inj["notes"])

        # 3. NFL dome + QB injury override (no network needed for dome stadium)
        nfl_intel = {
            "nfl_injuries": {
                "DET": {"qb_injury_delta": -0.11, "skill_loss_pts": 1.2, "notes": "QB Jared Goff (Out)"},
            }
        }
        ov_nfl = build_auto_game_override("NFL", "MIN", "DET", intel=nfl_intel)
        self.assertEqual(ov_nfl["is_dome"], 1)
        self.assertEqual(ov_nfl["wind_mph"], 0.0)
        self.assertAlmostEqual(ov_nfl["home_qb_injury_delta"], -0.11, places=3)
        # Only skill_loss_pts (-1.2) goes to score_adj_pts (qb_injury_delta feeds trained QB features directly)
        self.assertAlmostEqual(ov_nfl["home_score_adj_pts"], -1.2, places=3)

        # 4. ESPN BPI exact-first matching never lets 'Illinois St' overwrite 'Illinois'
        with tempfile.TemporaryDirectory() as tmpdir:
            bpi_cache = Path(tmpdir) / "ncaab_bpi.json"
            bpi_cache.write_text(
                json.dumps(
                    [
                        {"names": ["Illinois", "Illinois Fighting Illini"], "bpi": 28.0, "bpi_off": 18.0, "bpi_def": 10.0, "bpi_rank": 1.0},
                        {"names": ["Illinois St", "Illinois State Redbirds"], "bpi": 5.0, "bpi_off": 3.0, "bpi_def": 2.0, "bpi_rank": 97.0},
                    ]
                ),
                encoding="utf-8",
            )
            bpi_map = fetch_espn_ncaab_bpi_cached(["Illinois", "Duke"], cache_dir=tmpdir, ttl_seconds=999999)
            self.assertIn("Illinois", bpi_map)
            self.assertEqual(bpi_map["Illinois"]["bpi_rank"], 1.0)
            self.assertGreater(bpi_map["Illinois"]["kp_adjem"], 35.0)

        # 5. Best-value scorer propagates pregame_notes and anchor_source
        scored = score_best_value_play(
            {
                "sport": "NCAAB",
                "away_team": "Duke",
                "home_team": "Illinois",
                "side": "YES",
                "selection": "Duke ML (YES)",
                "price_paid": 0.45,
                "raw_model_prob": 0.54,
                "sharp_prob": 0.52,
                "sharp_books": ["draftkings"],
                "sharp_has_tier1": False,
                "kenpom_used": True,
                "anchor_source": "ESPN_BPI",
                "pregame_notes": "Weather: 18mph wind",
            }
        )
        self.assertEqual(scored["anchor_source"], "ESPN_BPI")
        self.assertEqual(scored["pregame_notes"], "Weather: 18mph wind")

    def test_dashboard_order_preview_slate_and_dry_run_gate(self) -> None:
        """Verify full-balance slate preview, one-time preview token, dry-run enforcement & cancel gate using a fake client only."""
        import json
        import os
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer

        from betting_analyst.dashboard import make_handler
        from betting_analyst.pm_us_trade import cancel_single_order_gateway, prepare_and_preview_slate_orders

        class _FakeAccount:
            def balances(self):
                return {"balances": [{"currentBalance": 800.0, "buyingPower": 500.0, "openOrders": 0.0, "unsettledFunds": 300.0}]}

        class _FakePortfolio:
            def positions(self, params=None):
                return {"positions": {"already-held-slug": {"netPositionDecimal": "10"}}, "eof": True}

        class _FakeMarkets:
            def retrieve_by_slug(self, slug):
                return {"market": {"slug": slug, "title": slug, "status": "MARKET_STATUS_OPEN", "orderPriceMinTickSize": "0.01", "minimumTradeQty": 1}}

            def bbo(self, slug):
                if slug == "stale-moved-slug":
                    return {"marketData": {"bestBid": {"value": "0.60"}, "bestAsk": {"value": "0.62"}}}
                return {"marketData": {"bestBid": {"value": "0.43"}, "bestAsk": {"value": "0.45"}}}

        class _FakeOrders:
            def __init__(self):
                self.previews = []
                self.created = []
                self.canceled = []

            def list(self, params=None):
                return {"orders": []}

            def preview(self, body):
                self.previews.append(body)
                return {"order": {"state": "ORDER_STATE_PREVIEW_OK"}}

            def create(self, payload):
                self.created.append(payload)
                return {"id": "ord_live_fake_1"}

            def cancel(self, oid, body):
                self.canceled.append((oid, body))
                return {}

            def retrieve(self, oid):
                return {"order": {"id": oid, "state": "ORDER_STATE_CANCELED", "cumQuantity": 0, "leavesQuantity": 0}}

        class _FakeClient:
            def __init__(self):
                self.account = _FakeAccount()
                self.portfolio = _FakePortfolio()
                self.markets = _FakeMarkets()
                self.orders = _FakeOrders()

        # Ensure POLYMARKET_LIVE_TRADING is NOT set
        prev_env = os.environ.pop("POLYMARKET_LIVE_TRADING", None)
        try:
            fake = _FakeClient()
            plays = [
                {
                    "sport": "NBA",
                    "event_slug": "nba-nyk-hou-2026-12-14",
                    "market_slug": "nba-nyk-hou-spread",
                    "side": "YES",
                    "selection": "NYK +4.5 (YES)",
                    "price_paid": 0.45,
                    "combined_prob": 0.55,
                    "fee_adj_ev_pct": 14.0,
                    "confidence_tier": "A+ (Strong)",
                    "signal_rank": 3,
                    "tick": 0.01,
                    "min_qty": 1,
                },
                {
                    "sport": "NBA",
                    "event_slug": "nba-lal-bos-2026-12-14",
                    "market_slug": "already-held-slug",
                    "side": "YES",
                    "selection": "LAL ML (YES)",
                    "price_paid": 0.45,
                    "combined_prob": 0.55,
                    "fee_adj_ev_pct": 12.0,
                    "confidence_tier": "A+ (Strong)",
                    "signal_rank": 3,
                    "tick": 0.01,
                    "min_qty": 1,
                },
                {
                    "sport": "NHL",
                    "event_slug": "nhl-car-nyr-2026-12-14",
                    "market_slug": "stale-moved-slug",
                    "side": "YES",
                    "selection": "CAR ML (YES)",
                    "price_paid": 0.45,
                    "combined_prob": 0.55,
                    "fee_adj_ev_pct": 12.0,
                    "confidence_tier": "A+ (Strong)",
                    "signal_rank": 3,
                    "tick": 0.01,
                    "min_qty": 1,
                },
            ]

            with tempfile.TemporaryDirectory() as tmpdir:
                audit_p = Path(tmpdir) / "audit.jsonl"
                slate = prepare_and_preview_slate_orders(
                    fake,
                    plays,
                    budget_usd=None,  # defaults to 100% of buyingPower ($500)
                    order_style="maker",
                    audit_path=audit_p,
                )
                self.assertEqual(slate["buying_power"], 500.0)
                self.assertEqual(len(slate["orders"]), 1)
                self.assertEqual(slate["orders"][0]["market_slug"], "nba-nyk-hou-spread")
                self.assertTrue(slate["orders"][0]["post_only"])
                self.assertEqual(slate["orders"][0]["price_paid_str"], "0.44")  # 1 tick below 0.45 bestAsk
                self.assertEqual(slate["orders"][0]["max_gross_fee"], 0.0)
                self.assertEqual(len(slate["skipped"]), 2)  # already-held + stale-moved
                self.assertEqual(len(fake.orders.created), 0)

                # Single-game MNF slate with equal sizing deploys ~100% of buying power across same-game legs
                mnf_plays = [
                    {
                        "sport": "NFL",
                        "event_slug": "nfl-pit-jax-2026-12-14",
                        "market_slug": "tsc-nfl-pit-jax-total-44pt5",
                        "side": "YES",
                        "selection": "Over 44.5 (YES)",
                        "price_paid": 0.45,
                        "combined_prob": 0.55,
                        "fee_adj_ev_pct": 12.0,
                        "confidence_tier": "A+ (Strong)",
                        "signal_rank": 3,
                        "tick": 0.01,
                        "min_qty": 1,
                    },
                    {
                        "sport": "NFL_PROPS",
                        "event_slug": "nfl-pit-jax-2026-12-14",
                        "market_slug": "prop-nfl-pit-jax-metcalf-60",
                        "side": "YES",
                        "selection": "DK Metcalf REC_YDS >=60 (YES)",
                        "price_paid": 0.45,
                        "combined_prob": 0.55,
                        "fee_adj_ev_pct": 11.0,
                        "confidence_tier": "A (Solid)",
                        "signal_rank": 2,
                        "tick": 0.01,
                        "min_qty": 1,
                    },
                ]
                mnf_slate = prepare_and_preview_slate_orders(
                    fake,
                    mnf_plays,
                    budget_usd=500.0,
                    order_style="maker",
                    sizing_strategy="equal",
                    audit_path=audit_p,
                )
                self.assertEqual(len(mnf_slate["orders"]), 2)
                self.assertGreater(mnf_slate["total_max_cost"], 480.0)  # not choked to 30% ($150)!

                # Cancel gateway must stay DRY_RUN when POLYMARKET_LIVE_TRADING is unset
                c_res = cancel_single_order_gateway(fake, "ord_123", "nba-nyk-hou-spread", confirm_live=True, audit_path=audit_p)
                self.assertEqual(c_res["mode"], "DRY_RUN")
                self.assertFalse(c_res["canceled"])
                self.assertEqual(len(fake.orders.canceled), 0)

                # Test HTTP preview -> one-time token submit (DRY_RUN) -> token reuse rejected (409)
                handler_cls = make_handler(
                    ledger_dir=Path(tmpdir),
                    reports_dir=Path(tmpdir),
                    bot_state_dir=Path(tmpdir),
                    include_account=True,
                    client_factory=lambda: fake,
                )
                srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
                port = srv.server_address[1]
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                try:
                    req1 = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/order/preview",
                        data=json.dumps({"market_slug": "nba-nyk-hou-spread", "side": "YES", "price_paid": "0.44", "quantity": 10, "order_style": "maker"}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req1, timeout=5) as resp:
                        prev_json = json.loads(resp.read().decode())
                    self.assertTrue(prev_json["ok"])
                    self.assertFalse(prev_json["trading_armed"])
                    token = prev_json["preview_token"]
                    self.assertTrue(token)

                    # Submit once -> DRY_RUN, zero real orders created
                    req2 = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/order/submit",
                        data=json.dumps({"preview_token": token, "confirm_live": True}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req2, timeout=5) as resp:
                        sub_json = json.loads(resp.read().decode())
                    self.assertTrue(sub_json["ok"])
                    self.assertEqual(sub_json["results"][0]["mode"], "DRY_RUN")
                    self.assertFalse(sub_json["results"][0]["submitted"])
                    self.assertEqual(len(fake.orders.created), 0)

                    # Reusing the same preview_token must fail with HTTP 409 (prevents double-click duplicates)
                    req3 = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/order/submit",
                        data=json.dumps({"preview_token": token, "confirm_live": True}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(req3, timeout=5)
                    self.assertEqual(ctx.exception.code, 409)
                finally:
                    srv.shutdown()
                    srv.server_close()
        finally:
            if prev_env is not None:
                os.environ["POLYMARKET_LIVE_TRADING"] = prev_env

    def test_custom_basket_ladder_and_combo_rfq_dry_run(self) -> None:
        """Verify custom per-bet preview, $0-fee Maker Price Ladder, and Combo/Round-Robin RFQ endpoints stay dry-run."""
        import json
        import os
        import tempfile
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer
        from pathlib import Path
        from betting_analyst.dashboard import DASHBOARD_HTML, make_handler

        # Ensure key UI anchors exist in DASHBOARD_HTML
        for anchor in ("NFL (Games + Props)", "Parlay / Combo Builder", "Round Robin", "Ladder Tool", "Show Top 8"):
            self.assertIn(anchor, DASHBOARD_HTML)

        class _FakeAccount:
            def balances(self) -> dict:
                return {"balances": [{"currentBalance": 600.0, "buyingPower": 600.0, "openOrders": 0.0}]}

        class _FakePortfolio:
            def positions(self, params: dict | None = None) -> dict:
                return {"positions": {}, "eof": True}

            def activities(self, params: dict | None = None) -> dict:
                return {"activities": [], "eof": True}

        class _FakeMarkets:
            def retrieve_by_slug(self, slug: str) -> dict:
                return {"market": {"slug": slug, "status": "MARKET_STATUS_OPEN", "orderPriceMinTickSize": "0.01", "minimumTradeQty": "1"}}

            def bbo(self, slug: str) -> dict:
                return {"marketData": {"bestBid": {"value": "0.43"}, "bestAsk": {"value": "0.45"}}}

        class _FakeOrders:
            def __init__(self) -> None:
                self.created: list[dict] = []

            def list(self) -> dict:
                return {"orders": []}

            def preview(self, payload: dict) -> dict:
                return {"order": payload}

            def create(self, payload: dict) -> dict:
                self.created.append(payload)
                return {"id": "should_never_happen"}

        class _FakeClient:
            def __init__(self) -> None:
                self.account = _FakeAccount()
                self.portfolio = _FakePortfolio()
                self.markets = _FakeMarkets()
                self.orders = _FakeOrders()
                self.combo_calls: list[tuple[str, str]] = []
                self.accept_calls: list[str] = []

            def _request(self, method: str, path: str, *, query: dict | None = None, body: dict | None = None, authenticated: bool = False) -> dict:
                self.combo_calls.append((method, path))
                if method == "POST" and path == "/v1/combos":
                    legs = (body or {}).get("legs") or []
                    return {"combo": {"id": f"crossd-test-{len(legs)}legs"}}
                if method == "POST" and path == "/v1/rfqs":
                    sym = (body or {}).get("symbol", "crossd-test")
                    return {"rfqId": f"rfq-{sym}"}
                if method == "GET" and path == "/v1/rfqs/quotes":
                    rid = (query or {}).get("rfqId", "rfq-1")
                    return {
                        "quotes": [
                            {
                                "id": f"q-{rid}",
                                "rfqId": rid,
                                "symbol": "crossd-test-2legs",
                                "status": "QUOTE_STATUS_ACTIVE",
                                "buyPrice": "0.2400",
                                "buyQtyDecimal": "102.50",
                            }
                        ]
                    }
                if method == "PUT" and "/accept" in path:
                    self.accept_calls.append(path)
                    return {"ok": True}
                raise AssertionError(f"Unexpected _request({method}, {path})")

        prev_env = os.environ.pop("POLYMARKET_LIVE_TRADING", None)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                fake = _FakeClient()
                handler_cls = make_handler(
                    ledger_dir=Path(tmpdir),
                    reports_dir=Path(tmpdir),
                    bot_state_dir=Path(tmpdir),
                    include_account=True,
                    client_factory=lambda: fake,
                    combo_pace_seconds=0.0,
                    combo_poll_seconds=0.2,
                )
                srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
                port = srv.server_address[1]
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                try:
                    def _post(path: str, payload: dict) -> dict:
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{port}{path}",
                            data=json.dumps(payload).encode(),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=5) as resp:
                            return json.loads(resp.read().decode())

                    # 1. Custom 4-bet straight basket preview
                    cust = _post(
                        "/api/order/preview-custom",
                        {
                            "order_style": "maker",
                            "items": [
                                {"market_slug": "nfl-g1", "side": "YES", "stake_usd": 25.0, "selection": "Over 44.5"},
                                {"market_slug": "nfl-g2", "side": "NO", "stake_usd": 50.0, "selection": "PIT +3.5"},
                                {"market_slug": "nba-g3", "side": "YES", "stake_usd": 30.0, "selection": "HOU -4.5"},
                                {"market_slug": "nhl-g4", "side": "YES", "stake_usd": 40.0, "selection": "Under 5.5"},
                            ],
                        },
                    )
                    self.assertTrue(cust["ok"])
                    self.assertEqual(len(cust["orders"]), 4)
                    self.assertEqual(cust["total_max_gross_fee"], 0.0)
                    self.assertTrue(cust["preview_token"])
                    self.assertEqual(len(fake.orders.created), 0)

                    # 2. Staggered 4-rung $0-fee Maker Price Entry Ladder
                    lad = _post(
                        "/api/order/preview-ladder",
                        {
                            "market_slug": "nfl-g1",
                            "side": "YES",
                            "budget_usd": 100.0,
                            "rungs": 4,
                            "step_ticks": 1,
                            "weight_curve": "front",
                            "selection": "Over 44.5",
                        },
                    )
                    self.assertTrue(lad["ok"])
                    self.assertEqual(len(lad["orders"]), 4)
                    self.assertEqual([o["price_paid_str"] for o in lad["orders"]], ["0.44", "0.43", "0.42", "0.41"])
                    self.assertLess(lad["avg_entry_price"], 0.44)
                    self.assertEqual(lad["total_max_gross_fee"], 0.0)
                    self.assertEqual(len(fake.orders.created), 0)

                    # 3. Round Robin / Parlay Combo RFQ Quote -> Dry-Run Accept -> Reuse Rejected (409)
                    cq = _post(
                        "/api/combo/quote",
                        {
                            "tickets": [
                                {
                                    "label": "RR #1: Leg A + Leg B",
                                    "legs": [
                                        {"market_slug": "nfl-g1", "side": "YES", "selection": "Over 44.5"},
                                        {"market_slug": "nfl-g2", "side": "NO", "selection": "PIT +3.5"},
                                    ],
                                    "stake_usd": 25.0,
                                },
                                {
                                    "label": "RR #2: Leg A + Leg C",
                                    "legs": [
                                        {"market_slug": "nfl-g1", "side": "YES", "selection": "Over 44.5"},
                                        {"market_slug": "nba-g3", "side": "YES", "selection": "HOU -4.5"},
                                    ],
                                    "stake_usd": 25.0,
                                },
                            ]
                        },
                    )
                    self.assertTrue(cq["ok"])
                    self.assertEqual(len(cq["quoted"]), 2)
                    self.assertEqual(cq["total_stake_usd"], 50.0)
                    self.assertGreater(cq["total_est_payout_usd"], 200.0)
                    ctok = cq["combo_token"]
                    self.assertTrue(ctok)

                    # Accept must stay DRY_RUN when POLYMARKET_LIVE_TRADING is unset
                    ca = _post("/api/combo/accept", {"combo_token": ctok, "confirm_live": True})
                    self.assertTrue(ca["ok"])
                    self.assertEqual(len(ca["results"]), 2)
                    self.assertTrue(all(r["mode"] == "DRY_RUN" and not r["submitted"] for r in ca["results"]))
                    self.assertEqual(len(fake.accept_calls), 0)

                    # Reusing combo_token must return HTTP 409
                    with self.assertRaises(urllib.error.HTTPError) as ctx2:
                        _post("/api/combo/accept", {"combo_token": ctok, "confirm_live": True})
                    self.assertEqual(ctx2.exception.code, 409)
                finally:
                    srv.shutdown()
                    srv.server_close()
        finally:
            if prev_env is not None:
                os.environ["POLYMARKET_LIVE_TRADING"] = prev_env

    def test_v3_models_and_nfl_props_v3_upgrades(self) -> None:
        from betting_analyst.model_lab import ConfigurableEnsemble, DEFAULT_CONFIGS_DIR, load_model_config
        from betting_analyst.pm_us_paper import DEFAULT_SPORT_CONFIGS
        from betting_analyst.pm_us_props import (
            DEFAULT_PROPS_CONFIG,
            PROP_MARKET_MAP,
            _extract_event_game_total,
            _extract_event_home_win_prob,
            compute_position_defense_multipliers,
            parse_pm_us_nfl_player_props,
            project_player_prop_prob,
        )

        # 1. Verify promoted v6 configs are active cleanly
        self.assertEqual(DEFAULT_SPORT_CONFIGS["NBA"].name, "nba_v6.json")
        self.assertEqual(DEFAULT_SPORT_CONFIGS["NHL"].name, "nhl_v6.json")
        self.assertEqual(DEFAULT_SPORT_CONFIGS["NFL"].name, "nfl_v6.json")
        self.assertEqual(DEFAULT_PROPS_CONFIG.name, "nfl_props_v4.json")
        self.assertEqual(len(PROP_MARKET_MAP), 12)
        self.assertIn("football_player_fantasy_points_ppr", PROP_MARKET_MAP)
        self.assertIn("football_player_rushing_attempts", PROP_MARKET_MAP)

        # 2. Verify 4-pillar ConfigurableEnsemble fits and predicts cleanly
        cfg = load_model_config(DEFAULT_CONFIGS_DIR / "nba_v3.json")
        self.assertTrue(cfg["ensemble"]["use_margin_prob_pillar"])
        rng = np.random.default_rng(7)
        n = 220
        elo_diff = rng.normal(0.0, 90.0, size=n)
        margin = 0.04 * elo_diff + rng.normal(0.0, 11.0, size=n)
        total = rng.normal(224.0, 14.0, size=n)
        syn = pd.DataFrame(
            {
                "elo_diff_home": elo_diff,
                "elo_prob_home": 1.0 / (1.0 + np.power(10.0, -elo_diff / 400.0)),
                "ridge_margin_home": 0.038 * elo_diff + rng.normal(0, 1.5, size=n),
                "ridge_total_exp": total + rng.normal(0, 2.0, size=n),
                "ridge_net_diff": 0.03 * elo_diff,
                "home_win": (margin > 0).astype(int),
                "margin_home": margin,
                "total_points": total,
            }
        )
        ens = ConfigurableEnsemble(cfg).fit(syn.iloc[:180])
        self.assertEqual(len(ens.prob_weights), 4)
        preds = ens.predict_frame(syn.iloc[180:])
        self.assertTrue(((preds["prob_ensemble"] >= 0.01) & (preds["prob_ensemble"] <= 0.99)).all())

        # 3. Verify _extract_event_game_total handles dict quotes + PPR_FPTS/RUSH_ATT parsing
        mock_ev = {
            "slug": "nfl-pit-jax-2026-12-14",
            "title": "PIT Steelers vs. JAX Jaguars",
            "startTime": "2026-12-15T01:15:00Z",
            "markets": [
                {
                    "slug": "tsc-nfl-pit-jax-2026-12-14-total-43pt5",
                    "sportsMarketType": "totals",
                    "status": "MARKET_STATUS_OPEN",
                    "line": 43.5,
                    "bestBidQuote": {"value": "0.49"},
                    "bestAskQuote": {"value": "0.51"},
                },
                {
                    "slug": "aec-nfl-pit-jax-2026-12-14",
                    "sportsMarketType": "moneyline",
                    "status": "MARKET_STATUS_OPEN",
                    "bestBidQuote": {"value": "0.35"},
                    "bestAskQuote": {"value": "0.37"},
                },
                {
                    "slug": "astatc-nfl-pit-jax-2026-12-14-fpts-bhatut-gte10",
                    "sportsMarketType": "football_player_fantasy_points_ppr",
                    "status": "MARKET_STATUS_OPEN",
                    "line": 10,
                    "question": "Will Bhayshul Tuten record 10+ fantasy points (PPR scoring)?",
                    "bestBidQuote": {"value": "0.46"},
                    "bestAskQuote": {"value": "0.56"},
                },
                {
                    "slug": "astatc-nfl-pit-jax-2026-12-14-ratt-bhatut-gte12",
                    "sportsMarketType": "football_player_rushing_attempts",
                    "status": "MARKET_STATUS_OPEN",
                    "line": 12,
                    "question": "Will Bhayshul Tuten record 12+ rushing attempts?",
                    "bestBidQuote": {"value": "0.46"},
                    "bestAskQuote": {"value": "0.54"},
                },
            ],
        }
        self.assertAlmostEqual(float(_extract_event_game_total(mock_ev) or 0.0), 43.5, places=2)
        self.assertAlmostEqual(float(_extract_event_home_win_prob(mock_ev) or 0.0), 0.64, places=2)
        parsed = parse_pm_us_nfl_player_props(mock_ev, "PIT", "JAX")
        self.assertEqual({p["prop_type"] for p in parsed}, {"PPR_FPTS", "RUSH_ATT"})

        # 4. Verify PASS_COMP legacy cache guard skips all-zero completions for active QB
        qb_legacy = pd.DataFrame(
            {
                "season": [2026] * 4,
                "week": [10, 11, 12, 13],
                "attempts": [30.0, 28.0, 32.0, 26.0],
                "completions": [0.0, 0.0, 0.0, 0.0],
                "targets": [0.0] * 4,
                "carries": [2.0] * 4,
            }
        )
        self.assertIsNone(project_player_prop_prob(qb_legacy, "completions", "count", 18.0))

        # 5. Verify position-specific opponent defense multipliers distinguish RB vs WR
        rows = []
        for wk in range(1, 9):
            rows.append({"season": 2026, "week": wk, "opponent_team": "PIT", "position": "RB", "rushing_yards": 50.0, "receiving_yards": 45.0, "receptions": 4.0, "carries": 14.0, "anytime_tds": 0.5, "scrimmage_yards": 95.0})
            rows.append({"season": 2026, "week": wk, "opponent_team": "BUF", "position": "RB", "rushing_yards": 110.0, "receiving_yards": 15.0, "receptions": 2.0, "carries": 18.0, "anytime_tds": 1.0, "scrimmage_yards": 125.0})
            rows.append({"season": 2026, "week": wk, "opponent_team": "PIT", "position": "WR", "rushing_yards": 0.0, "receiving_yards": 140.0, "receptions": 11.0, "carries": 0.0, "anytime_tds": 1.0, "scrimmage_yards": 140.0})
            rows.append({"season": 2026, "week": wk, "opponent_team": "BUF", "position": "WR", "rushing_yards": 0.0, "receiving_yards": 140.0, "receptions": 11.0, "carries": 0.0, "anytime_tds": 1.0, "scrimmage_yards": 140.0})
            rows.append({"season": 2026, "week": wk, "opponent_team": "KC", "position": "RB", "rushing_yards": 80.0, "receiving_yards": 25.0, "receptions": 3.0, "carries": 16.0, "anytime_tds": 0.8, "scrimmage_yards": 105.0})
            rows.append({"season": 2026, "week": wk, "opponent_team": "DAL", "position": "RB", "rushing_yards": 80.0, "receiving_yards": 25.0, "receptions": 3.0, "carries": 16.0, "anytime_tds": 0.8, "scrimmage_yards": 105.0})
        pos_m, _ = compute_position_defense_multipliers(pd.DataFrame(rows))
        self.assertLess(pos_m[("PIT", "RB", "rushing_yards")], 1.0)
        self.assertGreater(pos_m[("PIT", "RB", "receiving_yards")], 1.0)

        # 6. Verify is_upcoming_play filters out yesterday's and already-started games
        from datetime import datetime, timezone
        from betting_analyst.best_value import is_upcoming_play

        now_ref = datetime(2026, 12, 15, 14, 30, tzinfo=timezone.utc)
        self.assertFalse(is_upcoming_play({"event_date": "2026-12-14", "start_time": "2026-12-15T01:15:00Z"}, now_utc=now_ref))
        self.assertFalse(is_upcoming_play({"event_date": "2026-12-14"}, now_utc=now_ref))
        self.assertTrue(is_upcoming_play({"event_date": "2026-12-15", "start_time": "2026-12-16T00:00:00Z"}, now_utc=now_ref))
        self.assertTrue(is_upcoming_play({"event_date": "2026-12-15"}, now_utc=now_ref))

    def test_separated_pure_model_edge_and_book_scanner(self) -> None:
        from datetime import datetime, timezone
        from betting_analyst.best_value import rank_pure_model_plays, score_pure_model_play
        from betting_analyst.book_edge import scan_book_edge_sport
        from betting_analyst.dashboard import DASHBOARD_HTML
        from betting_analyst.sharp_consensus import parse_sharp_consensus

        # 1. Pure Model Edge must NEVER blend sharp_prob into fair value
        rec_a = {
            "sport": "NBA",
            "event_slug": "nba-nyk-hou-2026-12-15",
            "event_date": "2026-12-15",
            "start_time": "2026-12-16T01:00:00Z",
            "market_slug": "aec-nba-nyk-hou-2026-12-15",
            "market_type": "ML",
            "away_team": "NYK",
            "home_team": "HOU",
            "side": "NO",
            "selection": "HOU ML (NO)",
            "price_paid": 0.45,
            "maker_bid_price": 0.44,
            "market_mid_prob": 0.445,
            "raw_model_prob": 0.54,
            "sharp_prob": 0.42,  # deliberately lower — must NOT affect pure model fair prob!
            "sharp_has_tier1": True,
            "spread_cents": 1.0,
            "top3_book_depth_usd": 12000.0,
        }
        rec_b = {**rec_a, "sharp_prob": 0.72}
        out_a = score_pure_model_play(rec_a)
        out_b = score_pure_model_play(rec_b)
        self.assertEqual(out_a["model_prob"], 0.54)
        self.assertEqual(out_a["combined_prob"], 0.54)
        self.assertEqual(out_a["fee_adj_ev_pct"], out_b["fee_adj_ev_pct"])
        # Official Polymarket US taker fee at 0.45: 0.0695 * 0.45 * 0.55 = 0.01720125 => eff ~ 0.4672
        self.assertAlmostEqual(out_a["effective_cost"], 0.4672, places=3)
        self.assertAlmostEqual(out_a["fee_adj_ev_pct"], ((0.54 / (0.45 + 0.0695 * 0.45 * 0.55)) - 1.0) * 100.0, places=1)
        self.assertAlmostEqual(out_a["maker_ev_pct"], ((0.54 / 0.44) - 1.0) * 100.0, places=1)

        ranked_m = rank_pure_model_plays([rec_a], now_utc=datetime(2026, 12, 15, 15, 0, tzinfo=timezone.utc))
        self.assertEqual(len(ranked_m), 1)
        self.assertEqual(ranked_m[0]["source"], "pure_model")

        # 2. Standalone Book Scanner must use ONLY devigged sportsbooks vs PM US + taker fee (zero model!)
        odds_events = [
            {
                "id": "ev_bk1",
                "commence_time": "2026-12-16T01:00:00Z",
                "home_team": "Houston Rockets",
                "away_team": "New York Knicks",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "markets": [
                            {
                                "key": "h2h",
                                "outcomes": [
                                    {"name": "Houston Rockets", "price": -145},
                                    {"name": "New York Knicks", "price": 130},
                                ],
                            }
                        ],
                    }
                ],
            }
        ]
        sharp_map = parse_sharp_consensus(odds_events, "NBA")
        pm_events = [
            {
                "slug": "nba-nyk-hou-2026-12-15",
                "title": "New York Knicks vs. Houston Rockets",
                "startTime": "2026-12-16T01:00:00Z",
                "markets": [
                    {
                        "slug": "aec-nba-nyk-hou-2026-12-15",
                        "status": "MARKET_STATUS_OPEN",
                        "sportsMarketType": "basketball_team_full_game_winner",
                        "bestBidQuote": {"value": "0.50"},  # NO Ask = 1 - 0.50 = 0.50 vs Pinnacle HOU ~57.2%
                        "bestAskQuote": {"value": "0.51"},
                        "orderPriceMinTickSize": 0.01,
                    }
                ],
            }
        ]
        be_plays, be_meta = scan_book_edge_sport(
            "NBA",
            verify_live_book=False,
            pm_events=pm_events,
            sharp_map_override=sharp_map,
            now_utc=datetime(2026, 12, 15, 15, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(be_meta["matched_games"], 1)
        self.assertEqual(len(be_plays), 1)
        p = be_plays[0]
        self.assertEqual(p["source"], "book_edge")
        self.assertIsNone(p["raw_model_prob"])
        self.assertEqual(p["side"], "NO")
        self.assertIsNotNone(p["pinnacle_prob"])
        self.assertGreater(p["book_fair_prob"], 0.56)
        self.assertGreater(p["fee_adj_ev_pct"], 8.0)
        self.assertGreater(p["maker_ev_pct"], p["fee_adj_ev_pct"])
        self.assertTrue(p["sharp_has_tier1"])

        # 3. Verify NCAAB school-to-mascot bidirectional matcher (Polymarket -> Odds API)
        from betting_analyst.book_edge import _match_ncaab_to_sharp_team

        sharp_ncaab = [
            "Morehead St Eagles",
            "North Alabama Lions",
            "North Carolina Tar Heels",
            "NC State Wolfpack",
            "North Carolina St Wolfpack",
            "Ohio State Buckeyes",
            "Central Connecticut St Blue Devils",
            "Ole Miss Rebels",
            "Siena Saints",
        ]
        self.assertEqual(_match_ncaab_to_sharp_team("Morehead State", sharp_ncaab), "Morehead St Eagles")
        self.assertEqual(_match_ncaab_to_sharp_team("North Carolina", sharp_ncaab), "North Carolina Tar Heels")
        self.assertEqual(_match_ncaab_to_sharp_team("NC State", sharp_ncaab), "NC State Wolfpack")
        self.assertEqual(_match_ncaab_to_sharp_team("Central Connecticut State", sharp_ncaab), "Central Connecticut St Blue Devils")
        self.assertEqual(_match_ncaab_to_sharp_team("Ole Miss", sharp_ncaab), "Ole Miss Rebels")
        self.assertEqual(_match_ncaab_to_sharp_team("Siena", sharp_ncaab), "Siena Saints")

        # 4. Pure Model Play carries unblended Pinnacle Edge separately when Pinnacle is present
        self.assertIsNotNone(out_a["pinnacle_prob"])
        self.assertNotEqual(out_a["fee_adj_ev_pct"], out_a["pinnacle_taker_ev_pct"])

        # 5. Dashboard UI contains both Model Plays and Pinnacle Edge tabs + Pin Edge column
        self.assertIn("Model Plays", DASHBOARD_HTML)
        self.assertIn("Pinnacle Edge", DASHBOARD_HTML)
        self.assertIn("Pin Edge", DASHBOARD_HTML)


if __name__ == "__main__":
    unittest.main()



