"""Stage 4 (NFL): Matchup edges, weather/wind YAC shifts, QB tiers, and quantitative scoring projections."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class NFLTeamProfile:
    team: str
    off_epa_per_play: float
    def_epa_per_play: float
    pressure_rate_for: float
    pressure_rate_allowed: float
    rz_td_rate: float
    qb_tier: str  # "elite", "average", "limited"
    pass_epa_per_play: float | None = None
    rush_epa_per_play: float | None = None
    def_pass_epa_per_play: float | None = None
    def_rush_epa_per_play: float | None = None
    plays_per_game: float = 63.0
    rest_days: int = 7
    turnover_margin_per_game: float = 0.0


@dataclass(frozen=True)
class NFLGameProjection:
    matchup: str
    expected_home_score: float
    expected_away_score: float
    projected_margin_home: float
    projected_total: float
    score_std_home: float
    score_std_away: float
    score_corr: float
    feature_contributions: dict[str, float] = field(default_factory=dict)
    calibration_flags: list[str] = field(default_factory=list)


_QB_TIER_PTS: dict[str, float] = {
    "elite": 2.1,
    "above_average": 0.9,
    "average": 0.0,
    "limited": -1.8,
    "backup": -3.2,
}


def evaluate_nfl_matchup(
    away: NFLTeamProfile,
    home: NFLTeamProfile,
    wind_mph: float = 0.0,
    is_rain: bool = False,
) -> dict[str, object]:
    """Compute NFL matchup edge signals and calibration flags."""
    epa_edge = (home.off_epa_per_play - away.def_epa_per_play) - (
        away.off_epa_per_play - home.def_epa_per_play
    )
    home_pass_rush_adv = home.pressure_rate_for - away.pressure_rate_allowed
    away_pass_rush_adv = away.pressure_rate_for - home.pressure_rate_allowed

    flags: list[str] = []
    if wind_mph >= 15.0 or is_rain:
        flags.append("weather_yac_shift: downgrade deep passing; favor short-area YAC WRs/TEs/RBs.")
    if away.qb_tier == "limited" or home.qb_tier == "limited":
        flags.append("weak_qb_stacked_box_caution: expect stacked boxes; look for WR/TE checkdown volume.")
    if abs(home_pass_rush_adv) >= 0.06 or abs(away_pass_rush_adv) >= 0.06:
        flags.append("trench_mismatch: pressure advantage drives sacks, turnovers, and quick checkdowns.")

    return {
        "matchup": f"{away.team} @ {home.team}",
        "net_home_epa_edge": round(epa_edge, 4),
        "home_pass_rush_adv": round(home_pass_rush_adv, 4),
        "away_pass_rush_adv": round(away_pass_rush_adv, 4),
        "calibration_flags": flags,
    }


def project_nfl_game(
    away: NFLTeamProfile,
    home: NFLTeamProfile,
    wind_mph: float = 0.0,
    temp_f: float = 65.0,
    is_rain: bool = False,
    is_dome: bool = False,
    is_divisional: bool = False,
    neutral_site: bool = False,
    league_avg_team_pts: float = 22.5,
) -> NFLGameProjection:
    """Project NFL team scores, spread, total, and variance from sharp efficiency & situational inputs.

    Note: In NFL EPA convention, positive `off_epa_per_play` is better offense and
    negative `def_epa_per_play` is better defense (points allowed per play below average).
    """
    diag = evaluate_nfl_matchup(away, home, wind_mph=wind_mph, is_rain=is_rain)
    flags = list(diag["calibration_flags"])

    # Weight pass EPA higher (~2x) than rush EPA when split metrics are available
    def _weighted_off_epa(p: NFLTeamProfile) -> float:
        if p.pass_epa_per_play is not None and p.rush_epa_per_play is not None:
            return 0.68 * p.pass_epa_per_play + 0.32 * p.rush_epa_per_play
        return p.off_epa_per_play

    def _weighted_def_epa(p: NFLTeamProfile) -> float:
        if p.def_pass_epa_per_play is not None and p.def_rush_epa_per_play is not None:
            return 0.65 * p.def_pass_epa_per_play + 0.35 * p.def_rush_epa_per_play
        return p.def_epa_per_play

    h_plays = 0.5 * (home.plays_per_game + away.plays_per_game)
    h_matchup_epa = _weighted_off_epa(home) + _weighted_def_epa(away)
    a_matchup_epa = _weighted_off_epa(away) + _weighted_def_epa(home)

    # Convert EPA/play to points (shrunk ~0.62 to avoid overfitting sample noise)
    epa_scale = h_plays * 0.62
    home_pts = league_avg_team_pts + h_matchup_epa * epa_scale
    away_pts = league_avg_team_pts + a_matchup_epa * epa_scale

    # Trench pressure adjustment
    home_pr_adv = home.pressure_rate_for - away.pressure_rate_allowed
    away_pr_adv = away.pressure_rate_for - home.pressure_rate_allowed
    trench_margin = (home_pr_adv - away_pr_adv) * 14.0
    home_pts += 0.5 * trench_margin
    away_pts -= 0.5 * trench_margin

    # Red zone finishing adjustment (relative to 0.57 NFL avg TD rate, heavily regressed)
    rz_home = (home.rz_td_rate - 0.57) * 5.0
    rz_away = (away.rz_td_rate - 0.57) * 5.0
    home_pts += rz_home
    away_pts += rz_away

    # QB tier calibration
    qb_h = _QB_TIER_PTS.get(home.qb_tier.lower(), 0.0)
    qb_a = _QB_TIER_PTS.get(away.qb_tier.lower(), 0.0)
    home_pts += qb_h * 0.55
    away_pts += qb_a * 0.55

    # Turnover luck regression: extreme positive turnover margins mean-revert!
    to_reg_margin = -0.85 * (home.turnover_margin_per_game - away.turnover_margin_per_game)
    home_pts += 0.5 * to_reg_margin
    away_pts -= 0.5 * to_reg_margin

    # Home-field advantage (~1.85 pts modern NFL, slightly smaller in divisional games)
    hfa = 0.0 if neutral_site else (1.55 if is_divisional else 1.85)
    home_pts += 0.5 * hfa
    away_pts -= 0.5 * hfa

    # Rest / bye-week differential
    rest_diff = max(-7, min(7, home.rest_days - away.rest_days))
    rest_pts = 0.28 * rest_diff
    if home.rest_days >= 12 and away.rest_days <= 8:
        flags.append("home_bye_week_edge: extra prep favors scripted opening drives.")
    elif away.rest_days >= 12 and home.rest_days <= 8:
        flags.append("away_bye_week_edge: road team coming off bye.")
    home_pts += 0.5 * rest_pts
    away_pts -= 0.5 * rest_pts

    # Weather & dome total adjustment
    weather_total_delta = 0.0
    if is_dome:
        weather_total_delta += 1.25
        flags.append("dome_environment: clean footing and no wind slightly boost passing & FG range.")
    else:
        if wind_mph >= 12.0:
            weather_total_delta -= min(6.5, (wind_mph - 10.0) * 0.42)
        if is_rain:
            weather_total_delta -= 1.8
        if temp_f <= 32.0:
            weather_total_delta -= min(2.5, (32.0 - temp_f) * 0.08)

    home_pts = max(10.0, home_pts + 0.5 * weather_total_delta)
    away_pts = max(10.0, away_pts + 0.5 * weather_total_delta)

    # Divisional games are slightly tighter / lower variance
    if is_divisional:
        margin_raw = home_pts - away_pts
        shrink = 0.94
        mid = 0.5 * (home_pts + away_pts)
        home_pts = mid + 0.5 * margin_raw * shrink
        away_pts = mid - 0.5 * margin_raw * shrink
        flags.append("divisional_familiarity: slightly compressed spread edge.")

    # Empirical NFL per-team score std ≈ 9.6-10.3 with mild positive correlation (~0.12)
    std_base = 9.7 if is_dome else 10.0
    return NFLGameProjection(
        matchup=f"{away.team} @ {home.team}",
        expected_home_score=round(home_pts, 2),
        expected_away_score=round(away_pts, 2),
        projected_margin_home=round(home_pts - away_pts, 2),
        projected_total=round(home_pts + away_pts, 2),
        score_std_home=round(std_base, 2),
        score_std_away=round(std_base, 2),
        score_corr=0.12,
        feature_contributions={
            "epa_margin_pts": round((h_matchup_epa - a_matchup_epa) * epa_scale, 2),
            "trench_margin_pts": round(trench_margin, 2),
            "qb_tier_margin_pts": round((qb_h - qb_a) * 0.55, 2),
            "turnover_regression_pts": round(to_reg_margin, 2),
            "hfa_pts": round(hfa, 2),
            "rest_margin_pts": round(rest_pts, 2),
            "weather_total_pts": round(weather_total_delta, 2),
        },
        calibration_flags=flags,
    )
