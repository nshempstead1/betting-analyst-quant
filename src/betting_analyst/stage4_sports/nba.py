"""Stage 4 (NBA): Pace, efficiency ratings, Four Factors, rest/B2B fatigue, and quantitative projections."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class NBATeamProfile:
    team: str
    pace: float
    ortg: float
    drtg: float
    efg_pct: float
    is_road_b2b: bool = False
    is_home_b2b: bool = False
    is_3_in_4: bool = False
    rest_days: int = 1
    tov_pct: float = 13.5
    orb_pct: float = 25.0
    ftr: float = 0.25
    opp_3p_pct_allowed: float = 0.365  # Used for 3P% defense luck regression
    altitude_home: bool = False


@dataclass(frozen=True)
class NBAGameProjection:
    matchup: str
    projected_pace: float
    expected_home_score: float
    expected_away_score: float
    projected_margin_home: float
    projected_total: float
    score_std_home: float
    score_std_away: float
    score_corr: float
    feature_contributions: dict[str, float] = field(default_factory=dict)
    calibration_flags: list[str] = field(default_factory=list)


def evaluate_nba_matchup(
    away: NBATeamProfile,
    home: NBATeamProfile,
    consensus_spread_home: float,
) -> dict[str, object]:
    """Project expected pace, efficiency edge, and 4Q starter-minutes risk."""
    projected_pace = (away.pace + home.pace) / 2.0
    home_net = home.ortg - home.drtg
    away_net = away.ortg - away.drtg
    net_edge = home_net - away_net

    flags: list[str] = []
    if abs(consensus_spread_home) >= 10.5:
        flags.append("blowout_4q_risk: favor 1H/early-game angles over full-game starter overs.")
    if away.is_road_b2b:
        flags.append("road_b2b_fatigue: watch late-game legs, FT trips, and bench minutes.")
    if projected_pace >= 101.0:
        flags.append("high_pace_spot: elevated possession count boosts counting stats.")

    return {
        "matchup": f"{away.team} @ {home.team}",
        "projected_pace": round(projected_pace, 2),
        "net_rating_edge_home": round(net_edge, 2),
        "calibration_flags": flags,
    }


def project_nba_game(
    away: NBATeamProfile,
    home: NBATeamProfile,
    consensus_spread_home: float | None = None,
    neutral_site: bool = False,
    league_avg_ortg: float = 114.5,
    league_avg_pace: float = 99.0,
) -> NBAGameProjection:
    """Project NBA scores, pace, spread, and total with 3P% luck regression & fatigue edges."""
    # Harmonic/blended pace with mild regression toward league average
    raw_pace = 0.5 * (away.pace + home.pace)
    projected_pace = 0.85 * raw_pace + 0.15 * league_avg_pace
    if away.is_road_b2b or home.is_home_b2b:
        projected_pace -= 0.75  # Tired legs slow transition pace slightly

    # Opponent 3P% defense is ~80% noise; regress extreme lucky/unlucky DRtg!
    # Every +1% above 36.5% opp 3P% allowed inflates DRtg by ~1.1 pts of luck
    home_drtg_reg = home.drtg - (home.opp_3p_pct_allowed - 0.365) * 90.0 * 0.65
    away_drtg_reg = away.drtg - (away.opp_3p_pct_allowed - 0.365) * 90.0 * 0.65

    # Matchup offensive ratings per 100 possessions
    home_exp_ortg = home.ortg + away_drtg_reg - league_avg_ortg
    away_exp_ortg = away.ortg + home_drtg_reg - league_avg_ortg

    # Four-factors eFG% & turnover micro-adjustment
    ff_margin_per100 = (
        (home.efg_pct - away.efg_pct) * 18.0
        - (home.tov_pct - away.tov_pct) * 0.25
        + (home.orb_pct - away.orb_pct) * 0.12
    )
    home_exp_ortg += 0.25 * ff_margin_per100
    away_exp_ortg -= 0.25 * ff_margin_per100

    # Convert per-100 ratings to expected game points
    home_pts = home_exp_ortg * (projected_pace / 100.0)
    away_pts = away_exp_ortg * (projected_pace / 100.0)

    # Home court advantage (~2.35 pts modern NBA; +0.75 at Denver/Utah altitude)
    hfa = 0.0 if neutral_site else (3.10 if home.altitude_home else 2.35)
    home_pts += 0.5 * hfa
    away_pts -= 0.5 * hfa

    # Schedule fatigue penalties (historically among the strongest persistent NBA edges)
    fatigue_home = 0.0
    fatigue_away = 0.0
    flags: list[str] = []

    if away.is_road_b2b:
        fatigue_away -= 1.85
        flags.append("road_b2b_fatigue: watch late-game legs, FT trips, and bench minutes.")
    if home.is_home_b2b:
        fatigue_home -= 1.15
        flags.append("home_b2b_fatigue: modest efficiency dip on zero rest.")
    if away.is_3_in_4:
        fatigue_away -= 0.85
        flags.append("away_3_in_4_density: heavy schedule compression lowers road legs.")
    if home.is_3_in_4:
        fatigue_home -= 0.60
    if home.altitude_home and not neutral_site and away.rest_days <= 1:
        fatigue_away -= 0.55
        flags.append("altitude_short_rest: visiting team at altitude on short rest.")

    rest_diff = max(-3, min(3, home.rest_days - away.rest_days))
    rest_edge = 0.35 * rest_diff
    home_pts += fatigue_home + 0.5 * rest_edge
    away_pts += fatigue_away - 0.5 * rest_edge

    projected_margin = home_pts - away_pts
    ref_spread = consensus_spread_home if consensus_spread_home is not None else -projected_margin
    if abs(ref_spread) >= 10.5 or abs(projected_margin) >= 10.5:
        flags.append("blowout_4q_risk: favor 1H/early-game angles over full-game starter overs.")
    if projected_pace >= 101.0:
        flags.append("high_pace_spot: elevated possession count boosts counting stats.")
    if abs(home.opp_3p_pct_allowed - 0.365) >= 0.025 or abs(away.opp_3p_pct_allowed - 0.365) >= 0.025:
        flags.append("three_point_luck_regression: regressed unsustainable opponent 3P% defense.")

    # Empirical NBA scoring std scales with pace (~11.4 pts per team, corr ~0.26 via shared pace)
    pace_scale = (projected_pace / league_avg_pace) ** 0.5
    std_team = 11.4 * pace_scale

    return NBAGameProjection(
        matchup=f"{away.team} @ {home.team}",
        projected_pace=round(projected_pace, 2),
        expected_home_score=round(home_pts, 2),
        expected_away_score=round(away_pts, 2),
        projected_margin_home=round(projected_margin, 2),
        projected_total=round(home_pts + away_pts, 2),
        score_std_home=round(std_team, 2),
        score_std_away=round(std_team, 2),
        score_corr=0.26,
        feature_contributions={
            "net_rating_margin_pts": round(((home.ortg - home.drtg) - (away.ortg - away.drtg)) * (projected_pace / 100.0), 2),
            "three_pt_luck_reg_pts": round(((away_drtg_reg - away.drtg) - (home_drtg_reg - home.drtg)) * (projected_pace / 100.0), 2),
            "hfa_pts": round(hfa, 2),
            "fatigue_margin_pts": round((fatigue_home - fatigue_away) + rest_edge, 2),
        },
        calibration_flags=flags,
    )
