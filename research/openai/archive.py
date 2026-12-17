"""Cross-sport Round 3 historical context. No new model claims."""

import json
import sys
from pathlib import Path

import pandas as pd

from .forecast import sha
from .validation import blocks, loss, scores


def archive(root):
    result = []
    for sport in ["NFL", "NBA", "NHL", "NCAAB"]:
        base = root / sport
        for model in ["incumbent", "claude", "gemini", "openai"]:
            meta = json.loads((base / (model + ".json")).read_text())
            path = base / (model + ".csv")
            if any(
                sha(base / f) != meta[k]
                for f, k in [
                    ("data.csv", "data_sha256"),
                    ("folds.json", "folds_sha256"),
                    (path.name, "predictions_sha256"),
                ]
            ):
                raise ValueError("bad archive")
            d = pd.read_csv(path)
            if not d.game_id.is_unique:
                raise ValueError("duplicates")
            y = d.home_win.values
            p = d.prob_final_hybrid.values
            if model == "incumbent":
                ref = d.iloc[:, :3]
                benchmark = loss(p, y)
            pd.testing.assert_frame_equal(ref, d.iloc[:, :3])
            delta = loss(p, y) - benchmark
            metrics, _ = scores(p, y)
            lo, hi = blocks(d.game_date.values, delta)
            result.append(
                dict(
                    sport=sport,
                    agent=model,
                    version=meta["version"],
                    **metrics,
                    lo=lo,
                    hi=hi,
                )
            )
    return pd.DataFrame(result)


if __name__ == "__main__":
    archive(Path(sys.argv[1])).to_csv(sys.stdout, index=False, float_format="%.6f")
