"""Export strictly preseason NCAAB CBBD roster priors CSV for production/model_lab use.

Reads ONLY:
  - DuckDB `rosters` & `players` (preseason availability `{season-1}-10-15T00:00:00Z`)
  - DuckDB `games` & `team_statistics` strictly from `season - 1` (already finished before
    season `S` tips off) to compute incoming D1 transfer prior-school `AdjEM`

Writes gitignored `data/cache/ncaab_roster_priors.csv` with columns:
  season, team, returning_share, transfer_in_share, transfer_in_quality, avg_height, avg_exp

Zero look-ahead bias: every row for `season = S` depends ONLY on preseason `S` rosters,
`S - 1` rosters, and completed `S - 1` games.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from betting_analyst.ncaab_data import (
    _damp_blowout_pair,
    build_team_matcher,
    resolve_ncaab_team,
)
from betting_analyst.stage4_sports.ratings import GameScoreObs, fit_ridge_efficiency
from research.shared.db import DEFAULT_LAKE_ROOT, ResearchDatabase


def export_ncaab_roster_priors(
    lake_root: str | Path = DEFAULT_LAKE_ROOT,
    output_csv: str | Path = Path("data/cache/ncaab_roster_priors.csv"),
    games_csv: str | Path | None = None,
) -> pd.DataFrame:
    db = ResearchDatabase(lake_root, read_only=True)
    rosters_df = db.query_df(
        """
        SELECT r.season, r.team_id, r.player_id, r.available_at_ts,
               p.height_in, p.class_year
        FROM rosters r
        LEFT JOIN players p
          ON r.player_id = p.player_id AND r.season = p.season AND p.sport = 'NCAAB'
        WHERE r.sport = 'NCAAB'
        """
    )
    games_df = db.query_df(
        """
        SELECT g.game_id, g.season, g.home_team_id, g.away_team_id, g.home_team_name, g.away_team_name,
               ts.points_for AS home_score, ts.points_against AS away_score,
               ts.possessions, g.neutral_site
        FROM games g
        JOIN team_statistics ts
          ON g.game_id = ts.game_id AND ts.sport = 'NCAAB' AND ts.is_home = TRUE
        WHERE g.sport = 'NCAAB' AND ts.points_for IS NOT NULL AND ts.points_against IS NOT NULL
        """
    )

    if rosters_df.empty or games_df.empty:
        out = pd.DataFrame(
            columns=[
                "season",
                "team",
                "returning_share",
                "transfer_in_share",
                "transfer_in_quality",
                "avg_height",
                "avg_exp",
            ]
        )
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(output_csv, index=False)
        return out

    # Canonical team names from production ncaab_games.csv when provided, else DuckDB games
    if games_csv is not None and Path(games_csv).exists():
        prod_df = pd.read_csv(games_csv, usecols=["home_team", "away_team"])
        known_names = sorted(set(prod_df["home_team"].astype(str)).union(set(prod_df["away_team"].astype(str))))
    else:
        known_names = sorted(
            set(games_df["home_team_name"].astype(str)).union(set(games_df["away_team_name"].astype(str)))
        )
    matcher = build_team_matcher(known_names)

    # Map DuckDB team_id -> canonical production team name
    tid_to_canon: dict[str, str] = {}
    for row in games_df[["home_team_id", "home_team_name", "away_team_id", "away_team_name"]].to_dict(orient="records"):
        for tid_k, nm_k in (("home_team_id", "home_team_name"), ("away_team_id", "away_team_name")):
            tid = str(row[tid_k])
            if tid not in tid_to_canon:
                nm = str(row[nm_k]).strip()
                hit = resolve_ncaab_team(nm, matcher, allow_prefix=False)
                tid_to_canon[tid] = hit or nm

    def _canon_tid(raw_tid: str) -> str:
        if raw_tid in tid_to_canon:
            return tid_to_canon[raw_tid]
        slug = raw_tid.split(":")[-1].replace("_", " ").strip()
        hit = resolve_ncaab_team(slug, matcher, allow_prefix=False)
        canon = hit or slug
        tid_to_canon[raw_tid] = canon
        return canon

    # Compute end-of-season AdjEM per completed season strictly from that season's games
    season_end_adjem: dict[int, dict[str, float]] = {}
    for seas, grp in games_df.groupby("season"):
        obs: list[GameScoreObs] = []
        for r in grp.to_dict(orient="records"):
            ht = _canon_tid(str(r["home_team_id"]))
            at = _canon_tid(str(r["away_team_id"]))
            hs, as_ = float(r["home_score"]), float(r["away_score"])
            pace = max(45.0, float(r["possessions"]) if pd.notna(r.get("possessions")) else 68.5)
            h_o, a_o = 100.0 * hs / pace, 100.0 * as_ / pace
            h_od, a_od = _damp_blowout_pair(h_o, a_o, cap=22.0, scale=10.0)
            obs.append(GameScoreObs(ht, at, h_od, a_od, neutral_site=bool(r["neutral_site"])))
        if len(obs) >= 80:
            ridge = fit_ridge_efficiency(obs, alpha=16.0, decay_half_life=1600.0)
            teams_s = set(ridge.offense.keys()) | set(ridge.defense.keys())
            season_end_adjem[int(seas)] = {t: float(ridge.net_rating(t)) for t in teams_s}

    # Build (season, canonical_team) rosters & (season, player_id) -> canonical_team
    team_rosters: dict[tuple[int, str], dict[str, Any]] = {}
    player_team: dict[tuple[int, str], str] = {}
    for r in rosters_df.to_dict(orient="records"):
        seas = int(r["season"])
        ct = _canon_tid(str(r["team_id"]))
        pid = str(r["player_id"])
        slot = team_rosters.setdefault((seas, ct), {"pids": set(), "heights": [], "exps": []})
        slot["pids"].add(pid)
        if pd.notna(r.get("height_in")) and 60.0 <= float(r["height_in"]) <= 92.0:
            slot["heights"].append(float(r["height_in"]))
        cy = str(r.get("class_year") or "")
        if "-" in cy:
            try:
                start_s = int(cy.split("-")[0])
                slot["exps"].append(float(np.clip(seas - start_s, 0, 5)))
            except Exception:
                pass
        player_team[(seas, pid)] = ct

    rows_out: list[dict[str, Any]] = []
    for (seas, ct), slot in sorted(team_rosters.items()):
        pids = slot["pids"]
        n_p = len(pids)
        if n_p == 0:
            continue
        prev_em_map = season_end_adjem.get(seas - 1, {})
        # Check if prior season roster data exists at all before computing continuity
        has_prev_rosters = any(s0 == seas - 1 for s0, _ in team_rosters.keys())
        if has_prev_rosters:
            n_ret = 0
            xfr_ems: list[float] = []
            for pid in pids:
                pt = player_team.get((seas - 1, pid))
                if pt == ct:
                    n_ret += 1
                elif pt is not None and pt in prev_em_map:
                    xfr_ems.append(prev_em_map[pt])
            ret_share = round(n_ret / float(n_p), 5)
            xfr_share = round(len(xfr_ems) / float(n_p), 5)
            xfr_qual = round(float(np.mean(xfr_ems)), 4) if xfr_ems else np.nan
        else:
            ret_share = np.nan
            xfr_share = np.nan
            xfr_qual = np.nan

        avg_h = round(float(np.mean(slot["heights"])), 3) if slot["heights"] else np.nan
        avg_e = round(float(np.mean(slot["exps"])), 3) if slot["exps"] else np.nan
        rows_out.append(
            {
                "season": seas,
                "team": ct,
                "returning_share": ret_share,
                "transfer_in_share": xfr_share,
                "transfer_in_quality": xfr_qual,
                "avg_height": avg_h,
                "avg_exp": avg_e,
            }
        )

    out_df = pd.DataFrame(rows_out)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    return out_df


def main() -> None:
    p = argparse.ArgumentParser(description="Export strictly preseason NCAAB CBBD roster priors CSV")
    p.add_argument("--lake-root", default=str(DEFAULT_LAKE_ROOT))
    p.add_argument("--output-csv", default="data/cache/ncaab_roster_priors.csv")
    p.add_argument("--games-csv", default=None)
    args = p.parse_args()
    df = export_ncaab_roster_priors(args.lake_root, args.output_csv, args.games_csv)
    print(f"Exported {len(df)} strictly preseason NCAAB team-season roster prior rows -> {args.output_csv}")
    if not df.empty:
        print(df.groupby("season")[["returning_share", "transfer_in_share", "avg_height", "avg_exp"]].count())


if __name__ == "__main__":
    main()
