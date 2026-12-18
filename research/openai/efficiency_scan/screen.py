"""Exploratory one-contract, price-taking return screen. No order code."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from games import LAKE, C, load

rows = []


def record(venue, rule, x, cost, won, stress):
    z = x[["sport", "day", "key"]].copy()
    z["venue"] = venue
    z["rule"] = rule
    z["cost"] = cost
    z["won"] = won
    z["stress"] = stress
    z = z.dropna()
    z = z[(z.cost > 0) & (z.cost < 1)]
    if not z.empty:
        rows.append(z)


def pm(rule, x, yes):
    price = np.where(yes, x.p60, 1 - x.p60)
    active = np.where(yes, x.y, 1 - x.y)

    def cost(extra):
        a = np.minimum(1, price + extra)
        return a + np.ceil(100 * 0.0695 * a * (1 - a)) / 100

    record("print", rule, x, cost(0.01), active, cost(0.03))


def pm_value(rule, x, p):
    yes = p > x.p60
    use = abs(p - x.p60) >= 0.05
    pm(rule, x[use], yes[use])


def market(g):
    q = pd.concat([pd.read_parquet(s) for s in ["quotes.parquet", "totals.parquet"]])
    x = q.drop(columns="start").merge(g, on=["key", "sport"], validate="m:1")
    assert x.slug.is_unique
    x = x.sort_values("slug").reset_index(drop=True)
    x["y"] = np.select(
        [x.kind == "ml", x.kind == "spread"],
        [x.away_score > x.home_score, x.away_score + x.line > x.home_score],
        default=x.away_score + x.home_score > x.line,
    ).astype(int)
    m = x[x.kind == "ml"].copy()
    late = pd.read_parquet("delayed.parquet")
    late = late[(late.start - late.utc).dt.total_seconds() >= 21600].copy()
    late["y"] = (late.away_score > late.home_score).astype(int)
    late = late[abs(1 - late.p - late.price) >= 0.05]
    for delay in (5, 30):
        chosen = late[late[f"lag{delay}"].notna()].copy()
        chosen["p60"] = chosen[f"lag{delay}"]
        pm(f"delay{delay}", chosen, 1 - chosen.p > chosen.price)
    m = m.dropna(subset=["p60"])
    pm_value("model_1h", m, 1 - m.p)
    low = m[m.q60 <= 100]
    pm_value("thin_model", low, 1 - low.p)
    pm("thin_favorite", low, low.p60 >= 0.5)
    for name, u in [("6h", m.p360), ("first", m.open)]:
        good = (abs(m.p60 - u) >= 0.05) & (
            (m.start - m["first"]).dt.total_seconds() >= 21600
        )
        f = m[good]
        pm("follow_" + name, f, f.p60 > u[good])
        pm("fade_" + name, f, f.p60 < u[good])
    c = load("NCAAB")
    outside = ~(
        c.home_conf.isin(["CONF_2", "CONF_4", "CONF_7", "CONF_8", "CONF_23"])
        | c.away_conf.isin(["CONF_2", "CONF_4", "CONF_7", "CONF_8", "CONF_23"])
    )
    minor = m[m.game_id.isin(c[outside].game_id)]
    pm_value("non_major_model", minor, 1 - minor.p)
    pm("non_major_favorite", minor, minor.p60 >= 0.5)
    for kind in ["total", "spread"]:
        a = x[(x.kind == kind) & x.p60.notna()].copy()
        a["distance"] = abs(a.p60 - 0.5)
        center = (
            a.sort_values(["distance", "slug"]).drop_duplicates("key").set_index("key")
        )
        a = a.join(center[["line", "p60"]].add_prefix("anchor_"), on="key")
        a = a[
            (abs(a.line - a.anchor_line) >= 1)
            & a.p60.between(0.05, 0.95)
            & a.anchor_p60.between(0.30, 0.70)
        ].copy()
        sigma = a.sport.map(
            dict(
                zip(
                    ["NBA", "NHL", "NCAAB", "NFL", "NCAAF"],
                    [19, 2.5, 17, 14, 17] if kind == "total" else [13, 2, 12, 14, 16],
                    strict=True,
                )
            )
        )
        pred = ndtr(
            ndtri(a.anchor_p60)
            + (a.line - a.anchor_line) * (1 if kind == "spread" else -1) / sigma
        )
        a["edge"] = pred - a.p60
        one = a.loc[a.edge.abs().groupby(a.key).idxmax()]
        one = one[abs(one.edge) >= 0.05]
        pm("alt_" + kind, one, one.edge > 0)
        if kind == "total":
            a = (
                a[a.p60.between(0.15, 0.40)]
                .sort_values(["distance", "slug"])
                .drop_duplicates("key")
            )
            pm("alt_under", a, False)
    return m


def books():
    for s in ["NBA", "NHL", "NCAAB", "NFL", "NCAAF"]:
        d = load(s)
        d["key"] = d.game_id
        if s == "NFL":
            data = [
                (r.game_id, "close", r.home_moneyline, r.away_moneyline)
                for r in d.itertuples()
            ]
        elif s == "NCAAF":
            import polars as pl

            z = (
                pl.scan_parquet(
                    str(LAKE / "historical_sportsbook_odds/sport=NCAAF/*/*.parquet"),
                    hive_partitioning=False,
                )
                .filter(
                    (pl.col("market_type") == "ML")
                    & (pl.col("side_a_label") == "HOME")
                    & pl.col("is_closing_line")
                )
                .collect()
                .to_pandas()
            )
            d["ref"] = (
                "NCAAF:"
                + d.day
                + ":"
                + d.away_team.str.lower()
                + "@"
                + d.home_team.str.lower()
            )
            d = d.merge(
                z.sort_values("bookmaker")
                .drop_duplicates("game_id")
                .rename(columns={"game_id": "ref"})[
                    ["ref", "side_a_decimal_odds", "side_b_decimal_odds"]
                ],
                on="ref",
                validate="1:1",
            )
            data = [
                (r.game_id, "close", r.side_a_decimal_odds, r.side_b_decimal_odds)
                for r in d.itertuples()
            ]
        else:
            data = []
            for line in (
                (C / "espn_odds" / (s.lower() + ".jsonl")).read_text().splitlines()
            ):
                r = json.loads(line)
                for b in r["odds"]:
                    for k in ["open", "close"]:
                        z = b.get(k) or {}
                        data.append(
                            (r["game_id"], k, z.get("ml_home"), z.get("ml_away"))
                        )
        a = pd.DataFrame(data, columns=["game_id", "bucket", "h", "a"])
        a.game_id = a.game_id.astype(str)
        for k in ["h", "a"]:
            v = a[k].astype(float)
            a[k] = (
                1 / v
                if s == "NCAAF"
                else np.where(
                    abs(v) < 100,
                    np.nan,
                    np.where(v < 0, abs(v) / (100 + abs(v)), 100 / (100 + abs(v))),
                )
            )
        a = a[
            (a.h + a.a).between(1.0, 1.15)
            & a.h.between(0.02, 0.98)
            & a.a.between(0.02, 0.98)
        ].drop_duplicates(["game_id", "bucket"])
        a["fair"] = a.h / (a.h + a.a)
        for bucket, z in a.groupby("bucket"):
            f = d.merge(z, on="game_id", validate="1:1")
            choose = f.p > f.fair
            cost = np.where(choose, f.h, f.a)
            use = np.where(choose, f.p, 1 - f.p) - cost >= 0.03
            record(
                "book",
                bucket + "_model",
                f[use],
                cost[use],
                np.where(choose, f.home_win, 1 - f.home_win)[use],
                cost[use] + 0.01,
            )
            if bucket == "open":
                fav = f.h >= f.a
                ct = np.where(fav, f.h, f.a)
                record(
                    "book",
                    "open_favorite",
                    f,
                    ct,
                    np.where(fav, f.home_win, 1 - f.home_win),
                    ct + 0.01,
                )
        yield d.merge(a[a.bucket == "open"][["game_id", "fair"]], on="game_id")[
            ["game_id", "fair"]
        ]


def availability(g, times):
    # Prior report explicitly listed the player and the next report rules them out.
    ids = [
        "ATL",
        "BOS",
        "CLE",
        "NOP",
        "CHI",
        "DAL",
        "DEN",
        "GSW",
        "HOU",
        "LAC",
        "LAL",
        "MIA",
        "MIL",
        "MIN",
        "BKN",
        "NYK",
        "ORL",
        "IND",
        "PHI",
        "PHX",
        "POR",
        "SAC",
        "SAS",
        "OKC",
        "TOR",
        "UTA",
        "MEM",
        "WAS",
        "DET",
        "CHA",
    ]
    team = {str(1610612737 + i): name for i, name in enumerate(ids)}
    clubs = pd.concat([pd.read_parquet(f"games{y}.parquet") for y in [2026, 2027]])
    clubs["day"] = clubs.game_date.astype(str)
    for side in ["home", "away"]:
        clubs[side + "_team"] = clubs[side + "_team_id"].map(team)
    base = g[g.sport == "NBA"].merge(
        clubs.dropna(subset=["home_team", "away_team"])[
            ["game_id", "day", "home_team", "away_team", "home_team_id"]
        ],
        on=["day", "home_team", "away_team"],
        suffixes=("_espn", ""),
        validate="1:1",
    )
    x = pd.concat([pd.read_parquet(f"nba{y}.parquet") for y in (2026, 2027)]).merge(
        base[["game_id", "key", "start", "home_team_id"]], on="game_id"
    )
    x = x.join(times.rename("observed"), on="key")
    x = x[
        (x.report_time <= x.observed - pd.Timedelta(minutes=15)) & x.player_id.notna()
    ].sort_values("report_time")
    x["prev"] = x.groupby(["game_id", "player_id"]).status.shift()
    x = x[x.groupby(["game_id", "player_id"]).status.transform("last") == "Out"]
    x = x[
        (x.status == "Out")
        & x.prev.isin(["Questionable", "Probable", "Doubtful", "Available"])
    ].copy()
    x = x.drop_duplicates(["game_id", "player_id"], keep="last")
    x["impact"] = np.where(x.team_id == x.home_team_id, 1, -1)
    minutes = pd.concat(
        [pd.read_parquet(f"player_game_logs{y}.parquet") for y in (2026, 2027)]
    )
    minutes = minutes.sort_values("game_date")

    # Use strictly prior appearances, including for players absent from current box.
    minutes["through"] = pd.to_datetime(minutes.game_date) + pd.Timedelta(days=1)
    minutes["pool"] = minutes.groupby(["season", "player_id"])["min"].transform(
        lambda v: v.rolling(10, min_periods=3).mean()
    )
    x["asof"] = pd.to_datetime(x.game_date).astype("datetime64[us]")
    x = pd.merge_asof(
        x.sort_values("asof"),
        minutes[["season", "player_id", "pool", "through"]],
        by=["season", "player_id"],
        left_on="asof",
        right_on="through",
        direction="backward",
    )
    x["starter"] = x.impact * (x.pool >= 20)
    y = x.groupby("key").agg(
        impact=("impact", "sum"),
        starter=("starter", "sum"),
        news=("report_time", "max"),
    )
    print("NBA status changes", len(x), len(y))
    return y


def quoted(rule, x, yes):
    price = np.where(yes, x.ask, 1 - x.bid)

    def cost(add):
        q = np.minimum(1, price + add)
        return q + np.ceil(7 * q * (1 - q)) / 100

    record("quote", rule, x, cost(0.01), np.where(yes, x.won, 1 - x.won), cost(0.03))


def volatile(x):
    names = pd.read_parquet("players.parquet")[["name", "player_id"]]
    names = names[~names.name.duplicated(keep=False)]
    titles = {
        i["ticker"]: i["title"].split(":")[0]
        for i in json.loads(Path("exchange/NBAPTS.json").read_text())
    }
    x = x.assign(name=x.ticker.map(titles)).merge(names, on="name", validate="m:1")
    logs = pd.read_parquet("player_game_logs2027.parquet").sort_values("game_date")
    logs["sd"] = logs.groupby("player_id")["min"].transform(
        lambda a: a.rolling(10, min_periods=5).std()
    )
    logs["through"] = pd.to_datetime(logs.game_date).astype("datetime64[us]")
    x["on"] = pd.to_datetime(x.day).astype("datetime64[us]")
    x = pd.merge_asof(
        x.sort_values("on"),
        logs[["player_id", "through", "sd"]],
        left_on="on",
        right_on="through",
        by="player_id",
        allow_exact_matches=False,
    )
    print("NBA volatility coverage", x.sd.notna().sum(), (x.sd >= 8).sum())
    return x[x.sd >= 8]


def exchange(g, m, op):
    for f in sorted(Path("exchange").glob("*.csv")):
        t = pd.read_csv(f)
        if not len(t):
            continue
        t = t[t.start - t.end < 7200].copy()
        assert ((t.start - t.end) >= 3600).all()
        x = (
            t.sort_values("end")
            .drop_duplicates("ticker", keep="last")
            .merge(g.drop(columns="start"), on="key", validate="m:1")
        )
        x = x[(x.ask - x.bid <= 0.100001) & (x.bid >= 0.02) & (x.ask <= 0.98)].copy()
        x["mid"] = (x.bid + x.ask) / 2
        print(f.stem, len(x), x.key.nunique())
        if not f.stem.endswith("GAME"):
            if f.stem == "NBAPTS":
                v = volatile(x)
                quoted("volatile_under", v, False)
                quoted("volatile_over", v, True)
            name = f.stem.lower()
            quoted(name + "_over", x, True)
            quoted(name + "_under", x, False)
            quoted(name + "_favorite", x, x.mid >= 0.5)
            quoted(name + "_fade_longshot", x[x.mid <= 0.25], False)
            continue
        assert x.key.is_unique

        def test(label, v, p):
            side = p > v.mid
            select = np.where(side, p - v.ask, v.bid - p) >= 0.05
            quoted(label, v[select], side[select])

        test("model", x, x.p)
        # Later Polymarket print against an already completed Kalshi bar.
        earlier = x.merge(m[["key", "t60", "p60", "y"]], on="key")
        earlier = earlier[
            earlier.t60
            >= pd.to_datetime(earlier.end, unit="s", utc=True) + pd.Timedelta(minutes=5)
        ]
        pm_value("quote_vs_print", earlier, 1 - earlier.mid)
        z = x.merge(op, on="game_id", validate="1:1")
        test("book_open_vs_ask", z, z.fair)
        z = x.merge(m[["key", "p360", "t360"]], on="key")
        z = z[pd.to_datetime(z.end, unit="s", utc=True) >= z.t360]
        test("trade6h_vs_ask", z, 1 - z.p360)
        # Cross-exchange same-hour gap at an earlier completed candle, accessed with a delay.
        timed = x.merge(
            pd.read_parquet("delayed.parquet")[["key", "utc", "price"]], on="key"
        )
        timed = timed[
            pd.to_datetime(timed.end, unit="s", utc=True)
            >= timed.utc + pd.Timedelta(minutes=5)
        ]
        test("morning_vs_ask", timed, 1 - timed.price)
        timed = timed[abs(1 - timed.p - timed.price) >= 0.05]
        quoted("delayed_model", timed, timed.p > 1 - timed.price)
        if f.stem == "NBAGAME":
            news = availability(
                g, pd.to_datetime(x.set_index("key").end, unit="s", utc=True)
            )
            z = x.join(news, on="key").dropna(subset=["news"])
            prior = availability(
                g, pd.to_datetime(x.set_index("key").end - 3600, unit="s", utc=True)
            )
            for field in ["impact", "starter"]:
                older = x.join(prior, on="key").dropna(subset=["news"])
                older = older[older[field] != 0]
                quoted("aged_out_" + field, older, older[field] < 0)
                fresh = z[field] - prior[field].reindex(z.key, fill_value=0).to_numpy()
                quoted("recent_out_" + field, z[fresh != 0], fresh[fresh != 0] < 0)
                event = z[z[field] != 0]
                quoted("new_out_" + field, event, event[field] < 0)
                quoted("control_favorite_" + field, event, event.mid >= 0.5)
                quoted(
                    "new_out_" + field + "_active",
                    event[event.volume > 0],
                    event.loc[event.volume > 0, field] < 0,
                )
        quoted(
            "thin_favorite", x[x.volume <= 100], x.loc[x.volume <= 100, "mid"] >= 0.5
        )
        test("thin_model", x[x.volume <= 100], x.loc[x.volume <= 100, "p"])
        if f.stem == "NCAAMBGAME":
            c = load("NCAAB")
            powers = ["CONF_2", "CONF_4", "CONF_7", "CONF_8", "CONF_23"]
            small = x[
                x.game_id.isin(
                    c[~c.home_conf.isin(powers) & ~c.away_conf.isin(powers)].game_id
                )
            ]
            test("non_major_model", small, small.p)
            quoted("non_major_favorite", small, small.mid >= 0.5)


def ladders(g):
    for f in sorted(Path("alt").glob("*.csv")):
        check = pd.read_csv(f)
        assert (check.start - check.end).between(
            3600, 7199
        ).all() and check.ticker.is_unique
        d = check.drop(columns="start").merge(g, on="key", validate="m:1")
        family = "total" if "TOTAL" in f.stem else "spread"
        d = d[(d.ask - d.bid <= 0.100001) & (d.bid >= 0.02) & (d.ask <= 0.98)].copy()
        d["mid"] = (d.ask + d.bid) / 2
        d["dist"] = abs(d.mid - 0.5)
        d = d[d.duplicated("key", keep=False)]
        if not len(d):
            continue
        d = d.sort_values(["dist", "ticker"])
        anchor = d.drop_duplicates("key").set_index("key")
        other = d.drop_duplicates("key", keep="last").join(
            anchor[["line", "mid", "end"]].add_prefix("ref_"), on="key"
        )
        other = other[
            (other.end == other.ref_end) & (abs(other.line - other.ref_line) >= 1)
        ]
        # Convert spreads to home margin > signed threshold before shifting.
        center = other.ref_mid.copy()
        if family == "spread":
            center = np.where(other.ref_line < 0, 1 - center, center)
        widths = [19, 2.5, 17, 14, 17] if family == "total" else [13, 2, 12, 14, 16]
        sigma = other.sport.map(
            dict(zip(["NBA", "NHL", "NCAAB", "NFL", "NCAAF"], widths, strict=True))
        )
        p = ndtr(ndtri(center) - (other.line - other.ref_line) / sigma)
        if family == "spread":
            p = np.where(other.line < 0, 1 - p, p)
        choose = p > other.mid
        select = np.where(choose, p - other.ask, other.bid - p) >= 0.05
        quoted("ladder_" + family, other[select], choose[select])
        quoted("ladder_" + family + "_favorite", other, other.mid >= 0.5)
        print(f.stem, len(other))


def screen():
    rows.clear()
    g = pd.read_csv("games.csv")
    g.start = pd.to_datetime(g.start, utc=True)
    m = market(g)
    news = availability(g, m.set_index("key").t60)
    u = m.join(news, on="key").dropna(subset=["news"])
    u = u[u.news <= u.t60]
    for field in ["impact", "starter"]:
        event = u[u[field] != 0]
        pm("new_out_" + field, event, event[field] > 0)
    cases = pd.read_csv("../market/out.csv")
    cases = cases.merge(
        pd.read_csv("../market/games.csv")[["id", "home_team_id"]], on="id"
    )
    n = m[m.sport == "NCAAB"].copy()
    n["id"] = n.game_id.str[-9:].astype(int)
    n = n.merge(cases[["id", "team_id", "home_team_id"]], on="id")
    pm("known_out", n, n.home_team_id == n.team_id)
    op = pd.concat(list(books()))
    more = []
    for path in sorted(Path("openers").glob("*.json")):
        data = json.loads(path.read_text())
        if data:
            h, a = map(float, data[0])

            def prob(v):
                return 100 / (100 + v) if v > 0 else -v / (100 - v)

            if abs(h) >= 100 and abs(a) >= 100 and 1 <= prob(h) + prob(a) <= 1.15:
                more.append((path.stem.split("-", 1)[1], prob(h), prob(a)))
    fb = pd.DataFrame(more, columns=["game_id", "h", "a"]).merge(g, on="game_id")
    fb["fair"] = fb.h / (fb.h + fb.a)
    print("open pairs", fb.groupby("sport").size())
    for label, side in [
        ("open_model", fb.p > fb.fair),
        ("open_favorite", fb.fair >= 0.5),
    ]:
        cost = np.where(side, fb.h, fb.a)
        ok = (
            (np.where(side, fb.p, 1 - fb.p) - cost >= 0.03)
            if label == "open_model"
            else cost > 0
        )
        record(
            "book",
            label,
            fb[ok],
            cost[ok],
            (
                np.where(
                    side, fb.home_score > fb.away_score, fb.home_score < fb.away_score
                )
                * 1
            )[ok],
            cost[ok] + 0.01,
        )
    op = pd.concat([op, fb[["game_id", "fair"]]])
    z = m.merge(op, on="game_id")
    pm_value("book_open", z, 1 - z.fair)
    exchange(g, m, op)
    ladders(g)
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    screen().to_csv("ledger.csv", index=False)
