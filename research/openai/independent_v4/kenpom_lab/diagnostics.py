"""Private comparisons only. Source https://kenpom.com."""

from study import *
import os


def summarize(folder):
    g = read(folder / "private_predictions.csv")
    table = read(folder / "private_results.csv")
    assert g.game_id.is_unique and table.n.eq(len(g)).all() and (g.age >= 1).all()
    assert table.source.eq(source).all()
    checks = []
    for name, group in [
        ("all", g),
        *g.groupby("season"),
        ("early", g[g.games < 20]),
        ("later", g[g.games >= 20]),
        ("conference", g[g.same == 1]),
        ("cross", g[g.same == 0]),
    ]:
        if not len(group):
            continue
        for k, b in [
            ("dynamic", "kalman"),
            ("ratings_only", "kalman"),
            ("initialized", "kalman"),
            ("market_plus", "open_p_home"),
            ("market_plus", "market_control"),
        ]:
            checks.append(
                dict(
                    source=source,
                    segment=name,
                    method=k,
                    reference=b,
                    **score(group, group[b], group[k]),
                )
            )
    pd.DataFrame(checks).to_csv(folder / "private_segments.csv", index=False)
    print(
        table[
            (table.reference == "kalman")
            | ((table.method == "market_plus") & (table.reference != "kalman"))
        ][["method", "reference", "log_loss", "delta", "lo", "hi"]]
        .round(6)
        .to_string(index=False)
    )
    print(
        "weight and residual correlation", g.weight.mean(), g.error_correlation.mean()
    )
    lag = read(folder / "private_response.csv")
    print(
        "lead observations",
        len(lag),
        lag[["kalman_first", "external_first", "neither"]].sum().to_dict(),
    )
    print(
        pd.DataFrame(checks)
        .query("method=='dynamic'")[["segment", "n", "delta"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    folders = list(K.glob("official-*/private_results.csv"))
    assert len(folders) == 1
    summarize(folders[0].parent)
