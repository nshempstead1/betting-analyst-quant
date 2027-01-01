"""Round-2 pregame feature diversity for NBA and NCAAB (research-only, leak-free).

Every feature for a game on date D is a function ONLY of
  (a) games played by the same teams on dates strictly before D, and
  (b) pregame columns of that same row (EWMAs, rest days, ridge ratings, ...).
Same-day games never feed a feature (a team that plays twice on one date, which
happens twice in the NCAAB snapshot, sees only games before that date).

Nothing here changes any serving module or existing config. `add_r2_features`
returns a copy with extra `r2_*` columns; challenger configs opt in by listing
the column names. Families (used for ablation):

  V  scoring variance, asymmetric by venue, plus a margin z-score
  P  pace x efficiency-volatility interaction
  F  opponent-adjusted FT-rate (NCAAB) and 3PA-rate x opponent-eFG mismatch
  D  rest/schedule-density/road-streak fatigue, decayed, scaled by pace
  T  tempo clash (pace gap)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 20
MIN_PERIODS = 8
VENUE_WINDOW = 10
VENUE_MIN = 5
REST_TAU = 2.5
REST_CAP = 7.0
FTR_HALFLIFE = 10

FAMILIES: dict[str, list[str]] = {
    "V": [
        "r2_home_tot_std", "r2_away_tot_std", "r2_home_mar_std", "r2_away_mar_std",
        "r2_home_venue_tot_std", "r2_away_venue_tot_std",
        "r2_sigma_margin_hat", "r2_sigma_total_hat", "r2_margin_z_home",
    ],
    "P": ["r2_home_ortg_std", "r2_away_ortg_std", "r2_pace_x_ortg_std", "r2_ortg_std_gap"],
    "F": [
        "r2_home_def_ftr", "r2_away_def_ftr", "r2_ftr_adv_home", "r2_ftr_adv_away",
        "r2_ftr_adv_diff", "r2_ftr_adv_sum",
        "r2_three_x_defefg_home", "r2_three_x_defefg_away", "r2_three_x_defefg_diff", "r2_three_x_defefg_sum",
    ],
    "D": [
        "r2_rest_decay_home", "r2_rest_decay_away", "r2_fatigue_pace_edge",
        "r2_games7_home", "r2_games7_away", "r2_density_pace_edge", "r2_density_pace_sum",
        "r2_road_streak_away", "r2_home_stand_home", "r2_travel_pace_away",
    ],
    "T": ["r2_pace_gap_abs", "r2_pace_min", "r2_pace_gap_x_ortg"],
}

# Which families also help the total-points model (variance and tempo/density move totals).
TOTAL_FAMILIES = ("V", "P", "F", "D", "T")


def _long_frame(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, team) with that team's own-perspective results."""
    neutral = df["neutral_site"].fillna(0).astype(int) if "neutral_site" in df.columns else pd.Series(0, index=df.index)
    pace = df["actual_pace"].astype(float)
    base = {"game_id": df["game_id"].to_numpy(), "game_date": pd.to_datetime(df["game_date"]).to_numpy(),
            "total": df["total_points"].astype(float).to_numpy(), "pace": pace.to_numpy()}
    rows = []
    for side in ("home", "away"):
        opp = "away" if side == "home" else "home"
        sign = 1.0 if side == "home" else -1.0
        part = pd.DataFrame(base)
        part["side"] = side
        part["team"] = df[f"{side}_team"].to_numpy()
        part["is_road"] = (1 if side == "away" else 0) | neutral.to_numpy()  # neutral counts as road for both
        part["pts_for"] = df[f"{side}_score"].astype(float).to_numpy()
        part["pts_against"] = df[f"{opp}_score"].astype(float).to_numpy()
        part["margin"] = sign * df["margin_home"].astype(float).to_numpy()
        part["ortg_game"] = part["pts_for"] / part["pace"].replace(0, np.nan) * 100.0
        if {"ftr_h", "ftr_a"}.issubset(df.columns):
            part["ftr_for"] = df["ftr_h" if side == "home" else "ftr_a"].astype(float).to_numpy()
            part["ftr_against"] = df["ftr_a" if side == "home" else "ftr_h"].astype(float).to_numpy()
        rows.append(part)
    long = pd.concat(rows, ignore_index=True)
    return long.sort_values(["team", "game_date", "game_id"], kind="mergesort").reset_index(drop=True)


def _prior(group_stat: pd.Series, same_date_prev: pd.Series, by: pd.Series) -> pd.Series:
    """Shift a per-team stat so row k sees only games strictly before its date.

    shift(1) already excludes the current game; if the immediately preceding game was on the
    SAME date (a same-day double), shift once more so that game is excluded too.
    """
    s1 = group_stat.groupby(by).shift(1)
    s2 = s1.groupby(by).shift(1)
    return s1.where(~same_date_prev, s2)


def _team_features(long: pd.DataFrame) -> pd.DataFrame:
    g = long.groupby("team", sort=False)
    team = long["team"]
    same_date_prev = long["game_date"].eq(g["game_date"].shift(1))

    def roll_std(col: str) -> pd.Series:
        return g[col].transform(lambda s: s.rolling(WINDOW, min_periods=MIN_PERIODS).std(ddof=1))

    out = pd.DataFrame(index=long.index)
    out["tot_std"] = _prior(roll_std("total"), same_date_prev, team)
    out["mar_std"] = _prior(roll_std("margin"), same_date_prev, team)
    out["ortg_std"] = _prior(roll_std("ortg_game"), same_date_prev, team)

    # venue-specific total std: history restricted to games at the same venue type as THIS row
    gv = long.groupby(["team", "is_road"], sort=False)
    vstd = gv["total"].transform(lambda s: s.rolling(VENUE_WINDOW, min_periods=VENUE_MIN).std(ddof=1))
    vkey = long["team"].astype(str) + "|" + long["is_road"].astype(str)
    vprev_same = long["game_date"].eq(gv["game_date"].shift(1))
    out["venue_tot_std"] = _prior(vstd, vprev_same, vkey)

    # schedule density: games in the 7 days strictly before this game's date
    g7 = np.full(len(long), np.nan)
    for _, idx in long.groupby("team", sort=False).indices.items():
        dates = long["game_date"].to_numpy()[idx].astype("datetime64[D]")
        lo = np.searchsorted(dates, dates - np.timedelta64(7, "D"), side="left")
        hi = np.searchsorted(dates, dates, side="left")  # exclude same-date games
        g7[idx] = hi - lo
    out["games7"] = g7

    # consecutive road games / consecutive home games immediately before this game
    road_streak = np.zeros(len(long))
    home_stand = np.zeros(len(long))
    for _, idx in long.groupby("team", sort=False).indices.items():
        road = long["is_road"].to_numpy()[idx]
        r_run = h_run = 0
        for k, i in enumerate(idx):
            road_streak[i], home_stand[i] = r_run, h_run
            if road[k] == 1:
                r_run, h_run = r_run + 1, 0
            else:
                h_run, r_run = h_run + 1, 0
    out["road_streak"] = road_streak
    out["home_stand"] = home_stand

    if "ftr_against" in long.columns:
        ew = g["ftr_against"].transform(lambda s: s.ewm(halflife=FTR_HALFLIFE, min_periods=MIN_PERIODS).mean())
        out["def_ftr"] = _prior(ew, same_date_prev, team)
    out["game_id"] = long["game_id"].to_numpy()
    out["side"] = long["side"].to_numpy()
    return out


def _league_ftr_prior(long: pd.DataFrame) -> pd.Series:
    """League mean FT rate using only dates strictly before each game's date (indexed by game_id)."""
    if "ftr_for" not in long.columns:
        return pd.Series(dtype=float)
    daily = long.groupby("game_date")["ftr_for"].agg(["sum", "count"]).sort_index()
    cum = daily.cumsum().shift(1)
    mean_prior = (cum["sum"] / cum["count"]).rename("league_ftr")
    dates = long.drop_duplicates("game_id")[["game_id", "game_date"]]
    return dates.merge(mean_prior, left_on="game_date", right_index=True, how="left").set_index("game_id")["league_ftr"]


def add_r2_features(df: pd.DataFrame, sport: str) -> pd.DataFrame:
    """Return a copy of `df` with the r2_* feature columns attached (see module docstring)."""
    s = sport.strip().upper()
    if s not in {"NBA", "NCAAB"}:
        raise ValueError(f"r2 features are defined for NBA and NCAAB only, got {sport!r}")
    need = {"game_id", "game_date", "home_team", "away_team", "home_score", "away_score", "margin_home", "total_points", "actual_pace"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"missing columns for r2 features: {sorted(missing)}")

    work = df.copy()
    long = _long_frame(work)
    tf = _team_features(long)
    league_ftr = _league_ftr_prior(long)

    def side_frame(side: str) -> pd.DataFrame:
        part = tf[tf["side"] == side].drop(columns="side").set_index("game_id")
        return part.reindex(work["game_id"].to_numpy())

    h, a = side_frame("home"), side_frame("away")
    idx = work.index

    def col(name: str) -> pd.Series:
        return work[name].astype(float) if name in work.columns else pd.Series(np.nan, index=idx)

    exp_pace = 0.5 * (col("home_pace_ewma") + col("away_pace_ewma"))

    # --- V: scoring variance (asymmetric by venue) ---------------------------------------
    work["r2_home_tot_std"] = h["tot_std"].to_numpy()
    work["r2_away_tot_std"] = a["tot_std"].to_numpy()
    work["r2_home_mar_std"] = h["mar_std"].to_numpy()
    work["r2_away_mar_std"] = a["mar_std"].to_numpy()
    work["r2_home_venue_tot_std"] = h["venue_tot_std"].fillna(h["tot_std"]).to_numpy()
    work["r2_away_venue_tot_std"] = a["venue_tot_std"].fillna(a["tot_std"]).to_numpy()
    work["r2_sigma_margin_hat"] = np.sqrt(0.5 * (work["r2_home_mar_std"] ** 2 + work["r2_away_mar_std"] ** 2))
    work["r2_sigma_total_hat"] = np.sqrt(0.5 * (work["r2_home_venue_tot_std"] ** 2 + work["r2_away_venue_tot_std"] ** 2))
    work["r2_margin_z_home"] = col("ridge_margin_home") / work["r2_sigma_margin_hat"].replace(0, np.nan)

    # --- P: pace x efficiency volatility ----------------------------------------------------
    work["r2_home_ortg_std"] = h["ortg_std"].to_numpy()
    work["r2_away_ortg_std"] = a["ortg_std"].to_numpy()
    work["r2_pace_x_ortg_std"] = exp_pace * (work["r2_home_ortg_std"] + work["r2_away_ortg_std"]) / 100.0
    work["r2_ortg_std_gap"] = work["r2_home_ortg_std"] - work["r2_away_ortg_std"]

    # --- F: opponent-adjusted FT rate (NCAAB only: needs per-game ftr) and 3PA x opp-eFG -------
    if "def_ftr" in h.columns:
        lg = pd.Series(league_ftr.reindex(work["game_id"].to_numpy()).to_numpy(), index=idx)
        work["r2_home_def_ftr"] = h["def_ftr"].to_numpy()
        work["r2_away_def_ftr"] = a["def_ftr"].to_numpy()
        adv_h = 0.5 * (col("home_ftr_ewma") + work["r2_away_def_ftr"]) - lg
        adv_a = 0.5 * (col("away_ftr_ewma") + work["r2_home_def_ftr"]) - lg
        work["r2_ftr_adv_home"], work["r2_ftr_adv_away"] = adv_h, adv_a
        work["r2_ftr_adv_diff"], work["r2_ftr_adv_sum"] = adv_h - adv_a, adv_h + adv_a
    t_h = col("home_fg3a_rate_ewma") * col("away_opp_efg_pct_ewma")
    t_a = col("away_fg3a_rate_ewma") * col("home_opp_efg_pct_ewma")
    work["r2_three_x_defefg_home"], work["r2_three_x_defefg_away"] = t_h, t_a
    work["r2_three_x_defefg_diff"], work["r2_three_x_defefg_sum"] = t_h - t_a, t_h + t_a

    # --- D: decayed rest + schedule density + road streak, scaled by pace -------------------
    rest_h = np.exp(-np.clip(col("home_rest_days"), 0, REST_CAP) / REST_TAU)
    rest_a = np.exp(-np.clip(col("away_rest_days"), 0, REST_CAP) / REST_TAU)
    work["r2_rest_decay_home"], work["r2_rest_decay_away"] = rest_h, rest_a
    work["r2_fatigue_pace_edge"] = (exp_pace / 100.0) * (rest_a - rest_h)
    work["r2_games7_home"], work["r2_games7_away"] = h["games7"].to_numpy(), a["games7"].to_numpy()
    work["r2_density_pace_edge"] = (exp_pace / 100.0) * (work["r2_games7_away"] - work["r2_games7_home"])
    work["r2_density_pace_sum"] = (exp_pace / 100.0) * (work["r2_games7_away"] + work["r2_games7_home"])
    work["r2_road_streak_away"] = a["road_streak"].to_numpy()
    work["r2_home_stand_home"] = h["home_stand"].to_numpy()
    work["r2_travel_pace_away"] = work["r2_road_streak_away"] * exp_pace / 100.0

    # --- T: tempo clash -----------------------------------------------------------------------
    gap = (col("home_pace_ewma") - col("away_pace_ewma")).abs()
    work["r2_pace_gap_abs"] = gap
    work["r2_pace_min"] = np.minimum(col("home_pace_ewma"), col("away_pace_ewma"))
    work["r2_pace_gap_x_ortg"] = gap * (col("home_ortg_ewma") + col("away_ortg_ewma")) / 200.0

    return work


def family_columns(sport: str, families: list[str], df_columns: list[str] | None = None) -> list[str]:
    cols = [c for f in families for c in FAMILIES[f]]
    if df_columns is not None:
        cols = [c for c in cols if c in df_columns]
    return cols
