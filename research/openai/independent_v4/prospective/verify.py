"""Read-only receipt check and sanitized evidence export, no results required."""

from common import *
import csv, sys, math, hashlib
from collections import Counter


def check(s, day):
    b = batch(s, day)
    receipt = json.loads((b / "receipt.json").read_text())
    rows = list(csv.DictReader((b / "predictions.csv").open()))
    slate = json.loads((b / "slate.json").read_text())
    pins = json.loads(Path("pins.json").read_text())[s]
    assert receipt["files"] == pins
    for name in ["slate", "predictions"]:
        assert receipt[name] == sha(
            b / ("slate.json" if name == "slate" else "predictions.csv")
        )
    saved = utc(receipt["recorded_utc"])
    assert (
        datetime.fromtimestamp((b / "predictions.csv").stat().st_mtime, timezone.utc)
        <= saved
        <= utc(now())
    )
    expected = set()
    games = {x["game_id"]: x for x in slate}
    assert len(slate) == len(games) > 0
    for k, x in games.items():
        prefix = f"codex_{s.lower()}_"
        versions = [prefix + "full_3.1.0"]
        if s == "NCAAB":
            versions.append(prefix + "kalman_v4_shadow1")
        if x["open_p_home"] is not None:
            versions.extend(
                [
                    prefix + t
                    for t in [
                        "informed_3.1.0",
                        "residual_open_3.1.0",
                        "gate_v4_shadow1",
                    ]
                ]
            )
            if s == "NHL":
                versions.append("nhl-five-v4.0-dev")
        expected.update((k, v) for v in versions)
    evidence = {}
    for r in rows:
        k = r["game_id"]
        v = r["model_version"]
        x = games[k]
        expected.remove((k, v))
        assert all(
            r[key] == ("" if val is None else str(val))
            for key, val in x.items()
            if key != "observed_utc"
        )
        assert not any(
            r[key]
            for key in "home_score away_score actual_margin actual_total home_win close_p_home close_spread_home close_total".split()
        )
        assert r["train_cutoff_date"] == "2026-12-14" < day
        pred = utc(r["prediction_utc"])
        start = utc(r["scheduled_start_utc"])
        assert (
            utc(x["observed_utc"])
            == utc(r["feature_availability_utc"])
            == utc(r["data_cutoff_utc"])
            <= pred
            <= saved
            < start
        )
        assert (
            datetime.fromtimestamp((b / "receipt.json").stat().st_mtime, timezone.utc)
            < start
        )
        if any(r[key] for key in ["open_p_home", "open_spread_home", "open_total"]):
            assert utc(r["quote_utc"]) == utc(x["observed_utc"])
        assert 0 < float(r["p_home"]) < 1
        if v.endswith("3.1.0"):
            for key in ["pred_margin", "pred_total", "pred_margin_sd", "pred_total_sd"]:
                assert math.isfinite(float(r[key]))
            for line, prob, push in [
                ("open_total", "p_over", "total_push"),
                ("open_spread_home", "p_home_cover", "spread_push"),
            ]:
                if r[line]:
                    assert 0 <= float(r[prob]) <= 1 and 0 <= float(r[push]) < 1
        assert (
            r["model_sha256"] == hashlib.sha256(encode([v, pins]).encode()).hexdigest()
        )
        item = evidence.setdefault(v, dict(sha256=r["model_sha256"], games=0))
        item["games"] += 1
    assert not expected and len(set(r["prediction_utc"] for r in rows)) == 1
    return dict(
        sport=s,
        models=evidence,
        games=len(games),
        rows=len(rows),
        opening_ml=sum(x["open_p_home"] is not None for x in slate),
        prediction_utc=rows[0]["prediction_utc"],
        recorded_utc=receipt["recorded_utc"],
        scheduled_start_utc_counts=Counter(x["scheduled_start_utc"] for x in slate),
        runtime_s=receipt["runtime_s"],
        batch_sha256=receipt["predictions"],
        receipt_sha256=sha(b / "receipt.json"),
        spread_rows=sum(bool(r["p_home_cover"]) for r in rows),
        total_rows=sum(bool(r["p_over"]) for r in rows),
    )


if __name__ == "__main__":
    print(
        json.dumps(
            [check(s, sys.argv[1]) for s in sys.argv[2:]], indent=2, sort_keys=True
        )
    )
