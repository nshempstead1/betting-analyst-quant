from experiments.cache import *
import importlib.util, sys

p = O / "legacy.py"
assert sha(p) == "6150219fde1b1bf40ad918ea1e84ba80308e053ee23a3a518a55d935c3e42533"
spec = importlib.util.spec_from_file_location("old_ncaab", p)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
d, _ = data("NCAAB")
for kind, a, b, *_ in json.loads((D / "NCAAB/folds.json").read_text()):
    if kind != "outer":
        continue
    stop()
    path = O / f"legacy{a}.csv"
    if path.exists():
        continue
    assert d.game_date[a - 1] < d.game_date[a]
    start = time.monotonic()
    model = mod.OpenAIKalmanNCAAB().fit(d.iloc[:a])
    rows = []
    for r in d.iloc[a:b].itertuples():
        v = model.predict_game(
            away=r.away_team,
            home=r.home_team,
            neutral_site=bool(r.neutral_site),
            event_date=r.game_date,
        )
        rows.append([r.game_id, v["hybrid_home_prob"]])
    pd.DataFrame(rows, columns=["game_id", "kalman"]).to_csv(
        path.with_suffix(".tmp"), index=False
    )
    path.with_suffix(".tmp").replace(path)
    print(a, b, round(time.monotonic() - start, 2))
