"""Read-only numerical replay of the three sealed batches. Run under the research lock."""

from predict import *
from verify import check
from tempfile import TemporaryDirectory


def reject(x, day):
    try:
        validate(x, day)
    except AssertionError:
        return
    raise RuntimeError("invalid slate passed")


def run(day):
    with TemporaryDirectory(dir=root) as tmp:
        p = Path(tmp) / "fixture"
        save(p, "first")
        try:
            save(p, "second")
        except FileExistsError:
            pass
        assert p.read_text() == "first"
    for s in sports:
        check(s, day)
        b = batch(s, day)
        x = json.loads((b / "slate.json").read_text())
        reject([dict(x[0], home_score=1)], day)
        reject([dict(x[0], observed_utc=x[0]["scheduled_start_utc"])], day)
        reject([x[0], x[0]], day)
        reject([dict(x[0], scheduled_start_utc=x[0]["observed_utc"])], day)
        out, _ = generate(s, day, x)
        prior = list(csv.DictReader((b / "predictions.csv").open()))
        for r, t in zip(prior, out, strict=True):
            for k in cols:
                if k != "prediction_utc":
                    assert r[k] == ("" if t.get(k) is None else str(t[k])), (s, k)
        print(s, len(out), "exact replay")


if __name__ == "__main__":
    run(sys.argv[1])
