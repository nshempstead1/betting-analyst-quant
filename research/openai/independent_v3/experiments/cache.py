from models.graph import *
import os, hashlib, json, time

D = Path(os.environ["D"])
O = Path(os.environ["O"])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def data(s):
    path = D / s / "data.csv"
    d = prepare(pd.read_csv(path, dtype={"game_id": str}), s)
    return d, sha(path)


if __name__ == "__main__":
    for s in SPEC:
        stop()
        start = time.monotonic()
        d, digest = data(s)
        target = O / (s + ".npz")
        stamp = digest + sha(Path("models/graph.py"))
        if target.exists() and str(np.load(target)["stamp"]) == stamp:
            continue
        features = graph(d, s)
        assert np.isfinite(features["full"]).all()
        np.savez(
            O / "tmp.npz", **features, stamp=stamp, runtime=time.monotonic() - start
        )
        (O / "tmp.npz").replace(target)
        print(s, len(d), round(time.monotonic() - start, 2))
