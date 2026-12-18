"""Pregame roster estimates and separate retrospective scoring."""

from pathlib import Path

import numpy as np
import pandas as pd

from events import read


def allocate(base, weights):
    # Redistribute a regulation game without exceeding a 42-minute projection.
    m = np.asarray(base, float).copy()
    if m.sum() > 240:
        m *= 240 / m.sum()
    for _ in range(20):
        room = np.maximum(0, 42 - m)
        w = np.where(room > 1e-8, weights, 0)
        if w.sum() == 0 or m.sum() >= 239.99999:
            break
        m += np.minimum(room, w * (240 - m.sum()) / w.sum())
    return m


def model():
    news = pd.read_csv(
        "news.csv",
        dtype={"game_id": str, "team_id": str, "player_id": str, "away_team_id": str},
        parse_dates=["report_time"],
    )
    box = read("player_game_logs")
    box = box[
        (box.game_date.astype(str) < "2026-12-15") & ~box.game_id.str.startswith("001")
    ].copy()
    box["value"] = (
        box.pts
        + 0.4 * box.fgm
        - 0.7 * box.fga
        - 0.4 * (box.fta - box.ftm)
        + 0.7 * box.oreb
        + 0.3 * box.dreb
        + box.stl
        + 0.7 * box.ast
        + 0.7 * box.blk
        - 0.4 * box.pf
        - box.tov
    )
    by_team = {t: b.sort_values("game_date") for t, b in box.groupby("team_id")}
    reports = {
        k: d.sort_values("report_time") for k, d in read("nba").groupby("game_id")
    }
    predictions = []
    events = []
    for (ticker, ts), group in news.groupby(["ticker", "report_time"]):
        if Path("/opt/quant-lab-v2/state/STOP").exists():
            raise SystemExit
        r = group.iloc[0]
        statuses = reports[r.game_id]
        statuses = statuses[statuses.report_time <= ts].drop_duplicates(
            "player_id", keep="last"
        )
        event = {
            "ticker": ticker,
            "ts": int(ts.timestamp()),
            "start": int(pd.Timestamp(r.start).timestamp()),
            "day": r.day,
            "season": r.season,
            "won": int(r.home_score > r.away_score),
            "count": 0,
            "regular": 0,
            "minutes": 0.0,
            "loss": 0.0,
            "complete": True,
        }
        for team, players in group.groupby("team_id"):
            sign = 1 if team == r.away_team_id else -1
            event["count"] += sign * len(players)
            team_box = by_team[team]
            past = team_box[team_box.game_date.astype(str) < r.day]
            dates = past.game_date.unique()[-10:]
            past = past[past.game_date.isin(dates)]
            assert past.empty or str(past.game_date.max()) < r.day
            a = past.groupby("player_id")[["min", "pts", "reb", "ast", "value"]].sum()
            a["base"] = (a["min"] / max(len(dates), 1)).clip(upper=42)
            a["quality"] = (a.value + 24) / (a["min"] + 80)
            missing = players.set_index("player_id").prev.map(
                {
                    "Doubtful": 0.15,
                    "Questionable": 0.5,
                    "Probable": 0.85,
                    "Available": 1.0,
                }
            )
            gone = a.reindex(missing.index)
            if gone.base.isna().any() or len(dates) < 5:
                event["complete"] = False
            event["regular"] += sign * (gone.base >= 20).sum()
            event["minutes"] += sign * (gone.base * missing).sum()
            out = statuses[
                (statuses.team_id == team) & (statuses.status == "Out")
            ].player_id
            available = a[~a.index.isin(out) & (a.base > 0)].copy()
            if len(available) < 6 or available.base.sum() < 120:
                event["complete"] = False
                continue

            # Compare the two rotations with all other reported absences held fixed.
            def project(frame):
                return pd.Series(
                    allocate(frame.base, np.sqrt(frame.base) * (42 - frame.base)),
                    index=frame.index,
                )

            after = project(available)
            before = project(pd.concat([available, gone.dropna()]))
            if not np.isclose(after.sum(), 240):
                event["complete"] = False
            extra = (after - before.reindex(after.index)).clip(lower=0)
            substitute = (extra * available.quality).sum() / max(extra.sum(), 1e-6)
            event["loss"] += (
                sign * ((gone.quality - substitute) * gone.base * missing).sum()
            )
            if len(dates) < 5:
                continue
            actual = team_box[team_box.game_id == r.game_id].set_index("player_id")
            for pid, b in available.iterrows():
                row = {
                    "ticker": ticker,
                    "ts": event["ts"],
                    "team": team,
                    "player": pid,
                    "season": r.season,
                    "day": r.day,
                }
                for metric in ["min", "pts", "reb", "ast"]:
                    rate = 1 if metric == "min" else b[metric] / max(b["min"], 1)
                    row[metric + "_naive"] = rate * b.base
                    row[metric + "_replacement"] = rate * after[pid]
                    row[metric + "_actual"] = (
                        actual.loc[pid, metric] if pid in actual.index else 0
                    )
                predictions.append(row)
        events.append(event)
    pd.DataFrame(events).to_csv("events.csv", index=False)
    pd.DataFrame(predictions).to_csv("players.csv", index=False)


if __name__ == "__main__":
    model()
