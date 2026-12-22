"""Separate U02 research namespace. Live public schedules, no broker client."""

from u02 import *
from zoneinfo import ZoneInfo
import common, schedule, quotes, scan, grade
from common import utc, save, encode
from schedule import get, opening
from scipy.special import ndtr

ET = ZoneInfo("America/New_York")
STORE = O / "live"
STORE.mkdir(exist_ok=True)
common.root = quotes.store = scan.store = grade.store = STORE
sports = dict(common.sports, NFL="football/nfl", NCAAF="football/college-football")
series = dict(NBA=4, NCAAB=7, NHL=6, NFL=2, NCAAF=5)


def today():
    return dt.datetime.now(ET).date()


def read(p):
    return json.loads(p.read_text())


def slate(s, day):
    league = sports[s]
    url = (
        "https://site.api.espn.com/apis/site/v2/sports/"
        + league
        + "/scoreboard?dates="
        + day.replace("-", "")
        + "&limit=500"
        + {"NCAAF": "&groups=80", "NCAAB": "&groups=50"}.get(s, "")
    )
    items = get(url)["events"]
    official = {}
    if s == "NHL":
        for z in get("https://api-web.nhle.com/v1/schedule/" + day)["gameWeek"]:
            if z["date"] == day:
                for r in z["games"]:
                    if r["gameState"] in ["FUT", "PRE"]:
                        official[
                            r["homeTeam"]["abbrev"],
                            r["awayTeam"]["abbrev"],
                            utc(r["startTimeUTC"]),
                        ] = str(r["id"])
    seen = now()
    rows = []
    n = 0
    for e in items:
        t = utc(e["date"])
        if (
            e["status"]["type"]["state"] != "pre"
            or t.astimezone(ET).date().isoformat() != day
            or (t - utc(seen)).total_seconds() < 180
        ):
            continue
        c = e["competitions"][0]
        n += 1
        teams = {r["homeAway"]: r["team"] for r in c["competitors"]}
        if set(teams) != set(["home", "away"]):
            continue

        def ab(a):
            v = a["abbreviation"]
            return (
                {
                    "TB": "TBL",
                    "NJ": "NJD",
                    "SJ": "SJS",
                    "LA": "LAK",
                    "VEG": "VGK",
                    "UTAH": "UTA",
                    "MON": "MTL",
                    "NAS": "NSH",
                }.get(v, v)
                if s == "NHL"
                else {
                    "GS": "GSW",
                    "SA": "SAS",
                    "NO": "NOP",
                    "NY": "NYK",
                    "WSH": "WAS",
                    "PHO": "PHX",
                    "UTAH": "UTA",
                }.get(v, v)
                if s == "NBA"
                else v
            )

        h, a = [teams[k] for k in ["home", "away"]]

        def team(k):
            return k["location"] if s in ["NCAAB", "NCAAF"] else ab(k)

        def ident(k):
            return (
                str(k["id"])
                if s in ["NBA", "NCAAB", "NCAAF"]
                else {"WSH": "WAS", "LAR": "LA"}.get(ab(k), ab(k))
                if s == "NFL"
                else ab(k)
            )

        gid = official.get((ab(h), ab(a), t)) if s == "NHL" else str(e["id"])
        if not gid or ident(h) == ident(a):
            continue
        rows.append(
            dict(
                game_id=gid,
                game_date=day,
                scheduled_start_utc=t.isoformat(),
                observed_utc=seen,
                h=ident(h),
                a=ident(a),
                home_team=team(h),
                away_team=team(a),
                **opening(c),
            )
        )
    assert len(set(r["game_id"] for r in rows)) == len(rows)
    return n, rows


def pmf(mu, sd, nonnegative):
    lo = max(0 if nonnegative else -500, int(mu - 9 * sd))
    hi = int(mu + 9 * sd) + 2
    grid = np.arange(lo, hi)
    mass = np.diff(ndtr((np.arange(lo, hi + 1) - 0.5 - mu) / sd))
    mass /= mass.sum()
    return {str(k): float(v) for k, v in zip(grid, mass) if v > 1e-12}


def artifacts(s):
    registry = read(Path("versions.json"))[s]
    d = O / registry["directory"]
    for k, h in registry["hashes"].items():
        assert sha(d / k) == h
    return d


def generate(s, day, commit):
    check()
    assert today() <= dt.date.fromisoformat(day) <= today() + dt.timedelta(days=7)
    d = artifacts(s)
    n, sl = slate(s, day)
    print(s, day, "eligible", n, "mapped", len(sl))
    if not sl:
        return
    i = History(s, today().isoformat(), True)
    current = i.games()
    base = i.log.copy()
    assert len(current) > 0 and (
        today() - dt.date.fromisoformat(current.day.max())
    ).days <= (9 if s in ("NFL", "NCAAF") else 3)
    assert (
        0
        <= (utc(now()) - utc(read(sources.M)["published_utc"])).total_seconds()
        < 172800
    )
    i.shot = read(d / "enhanced.json")["shot"]
    current = i.enhanced(current)
    assert current.eh.notna().mean() > 0.75
    old = pd.read_parquet(d / "history.parquet")
    g = pd.concat(
        [old[old.season < i.years[0]], current[old.columns]], ignore_index=True
    )
    assert g.game_id.is_unique and g.day.is_monotonic_increasing and g.day.max() < day
    valid = set(g.h) | set(g.a)
    sl = [
        r
        for r in sl
        if {r["h"], r["a"]} <= valid and r["game_id"] not in set(g.game_id)
    ]
    if not sl:
        return
    dummy = pd.DataFrame(sl).rename(
        columns={
            "game_date": "day",
            "home_team": "home_location",
            "away_team": "away_location",
        }
    )
    frames = pd.concat(
        [
            g.astype(
                {"home_score": float, "away_score": float, "eh": float, "ea": float}
            ),
            dummy,
        ],
        ignore_index=True,
    )
    x = state(frames, True, -1)[0][-len(sl) :]
    # Confirm no upcoming outcome dependence with perturbed future scores and events.
    frames.loc[len(g) :, ["home_score", "away_score", "eh", "ea"]] = 999.0
    np.testing.assert_array_equal(x, state(frames, True, -1)[0][-len(sl) :])
    log = {}
    kval = kp(dummy, log) if s == "NCAAB" else None
    out = []
    proof = []
    cut = now()
    for arm in ARMS:
        m = read(d / (arm + ".json"))
        r = read(d / (arm + ".receipt"))
        full = arm != "fundamental"
        mat = x if full else x[:, :4]
        mu, p = predict(m["fit"], mat, kval if full else None)
        sd = np.sqrt(np.diag(m["fit"]["cov"]))
        idx = []
        for j, row in enumerate(sl):
            prob = float(p[j])
            target = mu[j].copy()
            if arm == "informed":
                q = row["open_p_home"]
                if q is None or not 0.001 < q < 0.999:
                    continue
                prob = float(blend(q, prob, m["weight"]))
                for a, line in enumerate([row["open_spread_home"], row["open_total"]]):
                    if line is not None:
                        target[a] = 0.8 * line * (-1 if a == 0 else 1) + 0.2 * target[a]
            assert 0 < prob < 1 and utc(cut) < utc(row["scheduled_start_utc"])
            out.append(
                dict(
                    row,
                    sport=s,
                    provider="codex",
                    model_version=m["version"],
                    model_sha256=r["model_artifact_hash"],
                    p_home=prob,
                    margin=pmf(target[0], sd[0], False),
                    total=pmf(target[1], sd[1], True),
                    history_through=g.day.max(),
                    data_cutoff_utc=cut,
                    kp_used=bool(full and kval is not None and np.isfinite(kval[j])),
                )
            )
            idx.append(j)
        files = dict(i.log, **log) if full else base
        proof.append(
            dict(
                version=m["version"],
                model_sha256=r["model_artifact_hash"],
                training_receipt_sha256=sha(d / (arm + ".receipt")),
                training_commit=r["code_commit"],
                inference_commit=commit,
                live_manifest_sha256=i.release,
                live_files=files,
                history_sha256=sha(d / "history.parquet"),
                history_games=len(g),
                observations_processed=sum(v["rows"] for v in files.values()),
                feature_names=r["features_used_inference"],
                feature_matrix_sha256=digest(mat[idx].tolist()),
                rows=len(idx),
                kp_rows=sum(
                    v["kp_used"] for v in out if v["model_version"] == m["version"]
                ),
                history_through=g.day.max(),
                state_through=(
                    dt.date.fromisoformat(day) - dt.timedelta(days=2)
                ).isoformat(),
                fallback="no KP adjustment for unavailable pair"
                if full and s == "NCAAB"
                else None,
                slate_sha256=digest(sl),
                schedule="ESPN pregame plus NHL official crosscheck"
                if s == "NHL"
                else "ESPN pregame",
                market="ESPN provider 100 observed opening"
                if arm == "informed"
                else None,
            )
        )
    check()
    t = now()
    assert min(utc(r["scheduled_start_utc"]) for r in out) > utc(t) + dt.timedelta(
        seconds=60
    )
    path = STORE / (s + "-" + day) / (t + ".json")
    rec = scan.persist(
        path, dict(prediction_utc=t, scheduled=n, forecasts=out, inference=proof)
    )
    assert utc(rec["recorded_utc"]) < min(utc(r["scheduled_start_utc"]) for r in out)
    print(
        "sealed",
        len(out),
        [q["rows"] for q in proof],
        proof[1]["kp_rows"],
        rec["recorded_utc"],
    )


if __name__ == "__main__":
    generate(*sys.argv[1:])
