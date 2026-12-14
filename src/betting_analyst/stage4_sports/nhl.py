"""Stage 4 (NHL): 5v5 xGF%, PDO luck regression, goalie GSAx, B2B backups & Poisson goal projections."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class NHLTeamProfile:
    team: str
    xgf_pct_5v5: float
    hdcf_pct: float
    goalie_gsax: float  # Season or rolling Goals Saved Above Expected (positive = elite goalie)
    pp_pct: float
    pk_pct: float
    is_b2b_backup: bool = False
    goals_for_pg: float = 3.05
    goals_against_pg: float = 3.05
    shots_for_pg: float = 30.0
    shots_against_pg: float = 30.0
    pdo_5v5: float = 100.0  # Sh% + Sv% (100.0 = league neutral; >102 lucky, <98 unlucky)
    rest_days: int = 1
    goalie_games_sample: int = 25


@dataclass(frozen=True)
class NHLGameProjection:
    matchup: str
    lambda_home_reg: float  # Expected regulation (60-min) goals for home team
    lambda_away_reg: float  # Expected regulation (60-min) goals for away team
    shared_pace_lambda: float  # Shared event-rate covariance component for bivariate Poisson
    expected_total_reg: float
    feature_contributions: dict[str, float] = field(default_factory=dict)
    calibration_flags: list[str] = field(default_factory=list)


def evaluate_nhl_matchup(away: NHLTeamProfile, home: NHLTeamProfile) -> dict[str, object]:
    """Evaluate 5v5 possession, goalie mismatch, and special-teams edge."""
    xgf_edge_home = home.xgf_pct_5v5 - away.xgf_pct_5v5
    gsax_edge_home = home.goalie_gsax - away.goalie_gsax
    special_teams_edge = (home.pp_pct - away.pk_pct) - (away.pp_pct - home.pk_pct)

    flags: list[str] = []
    if away.is_b2b_backup or home.is_b2b_backup:
        flags.append("b2b_backup_goalie: target opposing team total, high-danger shots, and PP1.")
    if abs(xgf_edge_home) >= 4.0:
        flags.append("possession_mismatch: monitor score-effect shot pushes if favorite leads early.")

    return {
        "matchup": f"{away.team} @ {home.team}",
        "xgf_edge_home": round(xgf_edge_home, 2),
        "gsax_edge_home": round(gsax_edge_home, 2),
        "special_teams_edge_home": round(special_teams_edge, 2),
        "calibration_flags": flags,
    }


def project_nhl_game(
    away: NHLTeamProfile,
    home: NHLTeamProfile,
    neutral_site: bool = False,
    league_avg_reg_goals: float = 2.92,
) -> NHLGameProjection:
    """Project NHL 60-minute regulation goal rates for Bivariate Poisson Monte Carlo simulation.

    Combines 5v5 expected-goal share, high-danger chance share, PDO luck regression,
    goalie GSAx per game, special teams, and B2B backup penalties.
    """
    diag = evaluate_nhl_matchup(away, home)
    flags = list(diag["calibration_flags"])

    # 1. Baseline scoring pace from blended goals & shot volume (shrunk to league average)
    shot_pace_home = (home.shots_for_pg + away.shots_against_pg) / 60.0
    shot_pace_away = (away.shots_for_pg + home.shots_against_pg) / 60.0
    base_h = 0.45 * (0.5 * (home.goals_for_pg + away.goals_against_pg)) + 0.55 * (league_avg_reg_goals * shot_pace_home)
    base_a = 0.45 * (0.5 * (away.goals_for_pg + home.goals_against_pg)) + 0.55 * (league_avg_reg_goals * shot_pace_away)

    # 2. 5v5 xGF% & High-Danger Chance Share edge (most predictive stable hockey signal)
    xgf_edge = (home.xgf_pct_5v5 - away.xgf_pct_5v5) / 100.0
    hdcf_edge = (home.hdcf_pct - away.hdcf_pct) / 100.0
    possession_goal_edge = 3.2 * xgf_edge + 1.4 * hdcf_edge
    lam_h = base_h + 0.5 * possession_goal_edge
    lam_a = base_a - 0.5 * possession_goal_edge

    # 3. PDO mean-reversion (teams running 103+ PDO regress hard; <97 PDO rebound)
    pdo_edge_home = -0.045 * ((home.pdo_5v5 - 100.0) - (away.pdo_5v5 - 100.0))
    lam_h += 0.5 * pdo_edge_home
    lam_a -= 0.5 * pdo_edge_home
    if abs(home.pdo_5v5 - 100.0) >= 2.2 or abs(away.pdo_5v5 - 100.0) >= 2.2:
        flags.append("pdo_regression_signal: extreme Sh%+Sv% luck regressed toward 100.0.")

    # 4. Goalie GSAx per game (Bayesian-shrunk by games played)
    h_gsax_pg = (home.goalie_gsax / max(15, home.goalie_games_sample)) * 0.72
    a_gsax_pg = (away.goalie_gsax / max(15, away.goalie_games_sample)) * 0.72
    # Better home goalie lowers away goals; better away goalie lowers home goals
    lam_a -= h_gsax_pg
    lam_h -= a_gsax_pg

    # 5. Special teams (~3.1 power plays/game each)
    # Neutral PP% ≈ 21%, neutral PK% ≈ 79% (so PP + PK - 100 ≈ 0)
    st_home_goals = ((home.pp_pct + (100.0 - away.pk_pct)) / 200.0 - 0.21) * 2.8
    st_away_goals = ((away.pp_pct + (100.0 - home.pk_pct)) / 200.0 - 0.21) * 2.8
    lam_h += st_home_goals
    lam_a += st_away_goals

    # 6. Home ice advantage (~+0.16 net goal edge = last change + crowd)
    hfa_goals = 0.0 if neutral_site else 0.16
    lam_h += 0.5 * hfa_goals
    lam_a -= 0.5 * hfa_goals

    # 7. B2B backup goalie & rest fatigue
    backup_delta_h = 0.0
    backup_delta_a = 0.0
    if away.is_b2b_backup:
        backup_delta_h += 0.28  # Home scores more vs tired road backup
    if home.is_b2b_backup:
        backup_delta_a += 0.24
    rest_diff = max(-2, min(2, home.rest_days - away.rest_days))
    rest_goals = 0.055 * rest_diff

    lam_h = max(1.35, min(4.85, lam_h + backup_delta_h + 0.5 * rest_goals))
    lam_a = max(1.35, min(4.85, lam_a + backup_delta_a - 0.5 * rest_goals))

    # Shared game-pace Poisson component (positive goal covariance from penalty-heavy / high-event games)
    shared_lam = round(0.14 * min(lam_h, lam_a), 4)

    return NHLGameProjection(
        matchup=f"{away.team} @ {home.team}",
        lambda_home_reg=round(lam_h, 4),
        lambda_away_reg=round(lam_a, 4),
        shared_pace_lambda=shared_lam,
        expected_total_reg=round(lam_h + lam_a, 3),
        feature_contributions={
            "possession_goal_edge": round(possession_goal_edge, 3),
            "pdo_regression_edge": round(pdo_edge_home, 3),
            "goalie_gsax_edge": round(h_gsax_pg - a_gsax_pg, 3),
            "special_teams_edge": round(st_home_goals - st_away_goals, 3),
            "backup_and_rest_edge": round((backup_delta_h - backup_delta_a) + rest_goals, 3),
            "home_ice_edge": round(hfa_goals, 3),
        },
        calibration_flags=flags,
    )
