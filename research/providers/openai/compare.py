"""Compare one OpenAI challenger with its frozen baseline on a development CSV."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from betting_analyst.model_lab import evaluate_config_walk_forward, load_model_config
from research.quant_lab.ncaaf_lab import evaluate_ncaaf_config
from research.quant_lab.seed_round1 import INCUMBENT_MAP

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def compare(sport: str, data_dir: Path) -> dict:
    path = (data_dir / f"{sport.lower()}_games.csv").resolve(strict=True)
    if "holdout" in (part.lower() for part in path.parts):
        raise ValueError("Only development snapshots are allowed")
    evaluate = evaluate_ncaaf_config if sport == "NCAAF" else evaluate_config_walk_forward
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        games = pd.read_csv(stream)
    if len(games) <= 300 or games["game_id"].isna().any() or games["game_id"].duplicated().any():
        raise ValueError("Expected over 300 games with unique non-null IDs")
    if "sport" in games and not games["sport"].eq(sport).all():
        raise ValueError("Unexpected sport in development data")
    result = {"sport": sport, "data_sha256": digest, "mc_sims": 500}
    for label, config in (
        ("incumbent", ROOT / INCUMBENT_MAP[sport][1]),
        ("challenger", HERE / sport.lower() / "challenger_v1.json"),
    ):
        report = evaluate(games, load_model_config(config), mc_sims_per_game=500)
        hybrid = report["models"]["final_ml_plus_mc_hybrid"]
        result[label] = {
            "version": report["model_version"],
            "games": report["oos_eval_games"],
            "dates": report["oos_date_range"],
            **{key: float(hybrid[key]) for key in ("log_loss", "brier", "ece")},
        }
    a, b = result["incumbent"], result["challenger"]
    if not a["games"] or (a["games"], a["dates"]) != (b["games"], b["dates"]):
        raise ValueError("Inconsistent evaluation windows")
    result["challenger_minus_incumbent"] = {k: b[k] - a[k] for k in ("log_loss", "brier", "ece")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sport", choices=INCUMBENT_MAP)
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.sport, args.data_dir), indent=2, allow_nan=False))
