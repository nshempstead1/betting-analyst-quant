"""Offline Codex U02 fundamental replay for 2025 and a stated 2026 cutoff.

Supply a single authorized ordinary game-history release, never a protected
holdout or another owner's export. The six source fields describe final scores
and matchups only. Date-only evidence cannot verify intraday availability.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import refit_2025 as u02

START = "2025-01-01"
PROTECTED = ("holdout", "protected", "blind_prediction", "prospective", "issued_plays",
             "paper_tracking", "private_prediction", "eval_submissions", "sportsdataio_trial")


def check_params(sport, release_id, through):
    if sport not in u02.SPORTS or not isinstance(release_id, str) or not release_id.strip():
        raise ValueError("sport and source release are required")
    if not isinstance(through, str) or dt.date.fromisoformat(through).isoformat() != through:
        raise ValueError("through must be YYYY-MM-DD")
    if not START <= through <= "2026-12-31" or through > dt.datetime.now(dt.timezone.utc).date().isoformat():
        raise ValueError("through must be a historical 2025 or 2026 date")


def ordered(history, sport, through):
    g = history.loc[:, u02.COLUMNS].copy()
    g["day"] = g.day.astype(str)
    if not g.day.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}").all():
        raise ValueError("day must be YYYY-MM-DD")
    pd.to_datetime(g.day, format="%Y-%m-%d", errors="raise")
    keep = g.day.le(through)
    if "sport" in history and not history.loc[keep, "sport"].astype(str).eq(sport).all():
        raise ValueError("sport mismatch")
    g = g.loc[keep].copy()
    if g.isna().any().any():
        raise ValueError("incomplete game history")
    for field in ("h", "a", "game_id"):
        g[field] = g[field].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        if g[field].eq("").any():
            raise ValueError("empty identifier")
    fixtures = list(zip(g.day, map(frozenset, zip(g.h, g.a))))
    if g.game_id.duplicated().any() or g.h.eq(g.a).any() or len(set(fixtures)) != len(g):
        raise ValueError("duplicate identifier, ambiguous fixture or same-team game")
    for field in ("home_score", "away_score"):
        scores = g[field].astype(float)
        if not np.isfinite(scores).all() or scores.lt(0).any() or scores.mod(1).ne(0).any():
            raise ValueError("invalid historical score")
        g[field] = scores
    if not g.day.lt(START).any() or not g.day.str.startswith("2025-").any():
        raise ValueError("need prior history and CY 2025 games")
    if through.startswith("2026-") and not g.day.str.startswith("2026-").any():
        raise ValueError("no 2026 games through the requested date")
    return g.sort_values(["day", "game_id"]).reset_index(drop=True)


def refit(history, sport, release_id, through):
    check_params(sport, release_id, through)
    games = ordered(history, sport, through)
    tied = games.home_score.eq(games.away_score)
    regular = games.loc[~tied]
    days = regular.day.to_numpy()
    # U02 excludes ties from updates. Still generate their pregame forecasts.
    x = np.zeros((len(games), 4))
    if len(regular) < 2:
        raise ValueError("insufficient non-tied training games")
    x[~tied] = u02.state(regular, False, -1)[0]
    for idx in games.index[tied & games.day.ge(START)]:
        prefix = games.loc[(~tied & (games.index < idx)) | (games.index == idx)]
        x[idx] = u02.state(prefix, False, -1)[0][-1]
    train_x = x[~tied]
    y = np.column_stack((regular.home_score - regular.away_score, regular.home_score + regular.away_score))
    version = f"codex_{sport.lower()}_fundamental_U02_CY2025_2026_refit"
    frames, folds = [], []
    for day, group in games.loc[games.day.ge(START)].groupby("day", sort=True):
        embargo = (dt.date.fromisoformat(day) - dt.timedelta(days=1)).isoformat()
        stop = int(days.searchsorted(embargo, side="left"))
        if stop < 2 or days[stop - 1] >= embargo:
            raise ValueError(f"insufficient lagged history for {day}")
        model = u02.fit(train_x[:stop], y[:stop])
        variance = np.diag(model["cov"])
        if not np.isfinite(variance).all() or (variance <= 0).any():
            raise ValueError(f"degenerate residual variance for {day}")
        params = json.dumps(model, sort_keys=True, allow_nan=False).encode()
        model_hash = hashlib.sha256(params).hexdigest()
        mu, p = u02.predict(model, x[group.index])
        if not np.isfinite(mu).all() or not np.isfinite(p).all():
            raise ValueError(f"invalid forecast for {day}")
        folds.append(dict(game_date=day, train_cutoff_date=days[stop-1], train_games=stop,
                          predictions=len(group), model_sha256=model_hash))
        frames.append(pd.DataFrame(dict(
            agent="codex", sport=sport, model_version=version, model_family="FUNDAMENTAL",
            game_id=group.game_id.to_numpy(), game_date=day, train_cutoff_date=days[stop-1],
            p_home=p, pred_margin=mu[:, 0], pred_total=mu[:, 1],
            pred_margin_sigma=float(np.sqrt(variance[0])), pred_total_sigma=float(np.sqrt(variance[1])),
            model_sha256=model_hash, input_release_id=release_id, timing_provenance=u02.PROVENANCE,
        )))
    result = pd.concat(frames, ignore_index=True)
    counts = result.game_date.str[:7].value_counts()
    return result, dict(
        agent="codex", sport=sport, model_version=version, model_family="FUNDAMENTAL",
        timing_provenance=u02.PROVENANCE, verification_tier="HISTORICALLY_RECONSTRUCTED",
        validated_for_profitability=False, input_release_id=release_id, input_columns=u02.COLUMNS,
        source_history_games=len(games), first_source_date=games.day.min(), through=through,
        last_game_date=games.day.max(), predictions=len(result), tied_games_excluded_from_fit=int(tied.sum()),
        yearly_counts=result.game_date.str[:4].value_counts().to_dict(),
        monthly_counts={str(m): int(counts.get(str(m), 0)) for m in pd.period_range(START, through, freq="M")},
        coverage="Supplied games only. Unobserved dates and missing matchups are not imputed.",
        fit_policy="Expanding daily U02 score-only refit. State and fit exclude D-1 and later.",
        folds=folds,
    )


def run(sport, history, release_id, out, through, expected_sha256):
    check_params(sport, release_id, through)
    for path in (history, out):
        if any(token in str(p).lower() for p in (path, path.resolve()) for token in PROTECTED):
            raise ValueError("protected path not allowed")
    if history.name != "history.parquet" or history.is_symlink() or not history.is_file():
        raise ValueError("explicit ordinary history.parquet file required")
    if out.exists():
        raise FileExistsError(out)
    if not re.fullmatch("[0-9a-f]{64}", expected_sha256 or "") or u02._digest(history) != expected_sha256:
        raise ValueError("history receipt hash mismatch")
    schema = pq.read_schema(history)
    kind = schema.field("day").type
    if pa.types.is_date(kind):
        cap = dt.date.fromisoformat(through)
    elif pa.types.is_string(kind) or pa.types.is_large_string(kind):
        cap = through
    else:
        raise ValueError("day must be a calendar date or ISO date string")
    columns = u02.COLUMNS + (["sport"] if "sport" in schema.names else [])
    # The input digest covers the entire authorized file, including any excluded dates.
    data = pd.read_parquet(history, columns=columns, engine="pyarrow", filters=[("day", "<=", cap)])
    if u02._digest(history) != expected_sha256:
        raise ValueError("input changed during read")
    result, receipt = refit(data, sport, release_id, through)
    out.mkdir(mode=0o700)
    target = out / "forecasts.parquet"
    result.to_parquet(target, index=False, engine="pyarrow")
    receipt.update(history_sha256=expected_sha256, code_sha256=u02._digest(Path(__file__)),
                   u02_code_sha256=u02._digest(Path(u02.__file__)), forecast_sha256=u02._digest(target),
                   recorded_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    meta = out / "receipt.json"
    with meta.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    (out / "receipt.sha256").write_text(f"{u02._digest(meta)}  receipt.json\n", encoding="ascii")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sport", required=True, choices=u02.SPORTS)
    parser.add_argument("--history", required=True, type=Path, help="owner-approved, ordinary history.parquet")
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--expected-sha256", required=True, help="digest from the source receipt")
    parser.add_argument("--through", required=True, help="inclusive historical YYYY-MM-DD")
    parser.add_argument("--out", type=Path, required=True, help="new private directory under an existing parent")
    receipt = run(**vars(parser.parse_args()))
    print(receipt["model_version"], receipt["yearly_counts"], u02.PROVENANCE)
