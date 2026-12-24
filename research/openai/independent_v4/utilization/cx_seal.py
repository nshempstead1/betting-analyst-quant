"""Post-evaluation private refit and aggregate-only verification evidence."""

from inventory import *
from refit_2025 import fit
import pandas as pd, numpy as np


def read(f):
    return json.loads(f.read_text())


def seal(s):
    d = O / s
    v = d / "v1"
    source = read(d / "source.json")
    data = read(d / "features.json")
    summary = read(v / "training.json")
    base = d / "baseline"
    baseline = read(base / "receipt.json")
    assert (
        sha(base / "receipt.json") == (base / "receipt.sha256").read_text().split()[0]
    )
    for f, k in [
        ("fixed.json", "artifact_sha256"),
        ("folds.json", "folds_sha256"),
        ("predictions.parquet", "forecast_sha256"),
    ]:
        assert sha(v / f) == summary[k]
    assert (
        sha(d / "history.parquet") == summary["input_sha256"]
        and sha(d / "features.npy") == summary["matrix_sha256"]
    )
    ev = v / ("evaluation_v2.json" if s == "NCAAB" else "evaluation.json")
    scores = read(ev)
    assert sorted(scores) == ["2025", "2026"]
    folds = read(v / "folds.json")
    for row in folds:
        assert (
            dt.date.fromisoformat(row["day"]) - dt.date.fromisoformat(row["through"])
        ).days >= 2
        if row["method"] == "fixed":
            assert row["through"] <= "2025-12-30"
    for a in summary["features"]:
        assert (
            len(
                {
                    r["artifact_hash"]
                    for r in folds
                    if r["method"] == "fixed"
                    and r["arm"] == a
                    and r["day"] >= "2026-01-01"
                }
            )
            == 1
        )
    g = pd.read_parquet(d / "history.parquet")
    X = np.load(d / "features.npy")[: len(g)]
    ok = (g.home_score != g.away_score).values
    Y = np.column_stack(
        [g.home_score - g.away_score, g.home_score + g.away_score]
    ).astype(float)
    assert g.day.max() <= "2026-12-21"
    shot = data.pop("shot")
    final = {
        a: fit(X[ok, : len(fields)], Y[ok]) for a, fields in summary["features"].items()
    }
    version = summary["version"] + "-post-eval"
    p = v / "research-only.json"
    dump(
        p,
        dict(
            version=version,
            models=final,
            shot=shot,
            market_weight=0.8,
            cutoff=g.day.max(),
        ),
    )
    src = source["inputs"].copy()
    for k in ["event_sources", "rotation_sources", "kp_sources"]:
        for key, item in data[k].items():
            if key in src:
                assert src[key]["sha256"] == item["sha256"]
            src[key] = item
    valid_kp = (
        {
            str(y): int(X[(g.day.str[:4] == str(y)).values, 16].sum())
            for y in [2025, 2026]
        }
        if s == "NCAAB"
        else {}
    )
    r = dict(
        code=sys.argv[2],
        baseline_source="4a84743b7782d17d1ace4ad28bcc9ccac9c00dcc",
        feature_fit_source="8ff701a43a9b727f49d6dec4e019e322dd22d5e6",
        release_sha256=sha(M),
        source=source,
        features=data,
        training=summary,
        calendar=baseline["monthly_counts"],
        score_receipt_sha256=sha(base / "receipt.json"),
        calendar_total=baseline["yearly_counts"],
        price_evaluation_hash=sha(ev),
        first_evaluation_hash=sha(v / "evaluation.json"),
        post_evaluation=dict(
            version=version,
            status="TRAINED_RESEARCH_ONLY",
            sha256=sha(p),
            examples=int(ok.sum()),
            cutoff=g.day.max(),
            feature_sets=summary["features"],
            market_wrapper="0.8 market logit, 0.2 final independent arm logit",
            direct_live_reads=0,
        ),
        shot_fit={k: v for k, v in shot.items() if k != "coefficients"}
        if shot
        else None,
        unique_input_objects=len(src),
        input_rows=sum(f["rows"] for f in src.values()),
        kp_pairs=valid_kp,
        verified_utc=now(),
    )
    for item in [r, scores]:
        for banned in [
            "/opt/",
            "/root/",
            '"coefficients":',
            '"weights":',
            '"home_team":',
            '"game_id":',
        ]:
            assert banned not in json.dumps(item), banned
    dump(O / "public" / (s + "-receipt.json"), r)
    dump(O / "public" / (s + "-scores.json"), scores)
    print(
        s,
        r["calendar_total"],
        r["post_evaluation"]["examples"],
        r["unique_input_objects"],
    )


if __name__ == "__main__":
    seal(sys.argv[1])
