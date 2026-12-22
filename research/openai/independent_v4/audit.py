from pool import *
from candidate import freeze, predict
from roster import starters
import platform, scipy

if __name__ == "__main__":
    assert len(starters((I / "dev-roster.htm").read_bytes())) == 2
    assert starters(b"no bold lineup") == []
    g = read(O / "symmetric.csv")
    c = freeze(g)
    for bad in [
        (0.5, c["through"], 0),
        (0, "2026-12-15", 1),
        (0.5, "2026-12-15", np.nan),
    ]:
        try:
            predict(c, bad[1], bad[0], bad[2])
        except ValueError:
            pass
        else:
            raise AssertionError
    assert predict(c, "2026-12-15", 0.5, 0.1) > predict(c, "2026-12-15", 0.5, 0)
    meta = {}
    weights = []
    for s in SPORTS:
        d = read(O / (s + "-gate.csv"))
        assert len(d) == len(dataset(s))
        assert d[["adaptive_weight", "online_weight", "forget_weight"]].min().min() >= 0
        assert d[["adaptive_weight", "online_weight", "forget_weight"]].max().max() <= 1
        for name, sub in [
            ("all", d),
            ("low_se", d[d.se <= d.se.quantile(0.25)]),
            ("high_se", d[d.se >= d.se.quantile(0.75)]),
        ]:
            weights.append(
                dict(
                    sport=s,
                    group=name,
                    n=len(sub),
                    **{
                        k: sub[k + "_weight"].mean()
                        for k in ["adaptive", "online", "forget"]
                    },
                )
            )
        meta[s] = dict(
            ids=hashlib.sha256("\n".join(d.game_id).encode()).hexdigest(),
            data=sha(T / f"dev/{s}/data.csv"),
            forecast=sha(T / f"out/{s}.csv"),
            market=sha(T / f"out/submission/predictions/{s.lower()}_codex_full.csv"),
            from_date=d.game_date.min(),
            last_date=d.game_date.max(),
            n=len(d),
        )
    files = (
        list((O / "nfl").glob("*.json"))
        + list(I.rglob("*.parquet"))
        + list(I.rglob("*.csv"))
        + list((T / "goalie").glob("*.json"))
    )
    meta["extra_inputs_sha256"] = hashlib.sha256(
        "".join(sha(p) for p in sorted(files)).encode()
    ).hexdigest()
    meta["software"] = [
        platform.python_version(),
        np.__version__,
        pd.__version__,
        scipy.__version__,
    ]
    pd.DataFrame(weights).to_csv(O / "weights.csv", index=False, float_format="%.6f")
    write(O / "manifest.json", meta)
    print(
        "Roster, scoring guards, gate ranges and IDs checked",
        sum(r["n"] for r in weights if r["group"] == "all"),
    )
