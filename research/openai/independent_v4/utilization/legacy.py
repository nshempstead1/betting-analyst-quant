"""Read sealed Codex batch metadata only. No outcomes or grading files."""

from inventory import *
import pandas as pd

T = L / "data/artifacts/openai-independent-v3"
V = L / "data/artifacts/openai-independent-v4"


def collect():
    out = []
    batches = {}
    sources = {}
    for paper in [False, True]:
        d = V / ("paper" if paper else "forecast") / "data"
        for s in ["NBA", "NHL", "NCAAB"]:
            f = T / "dev" / s / "data.csv"
            h = pd.read_csv(f, usecols=["game_id", "season", "game_date"])
            assert h.game_id.is_unique
            for meta in sorted(
                d.glob(s + "-????-??-??/" + ("*.receipt" if paper else "receipt.json"))
            ):
                check()
                r = json.loads(meta.read_text())
                if paper:
                    raw = meta.with_suffix(".json")
                    assert sha(raw) == r["sha256"]
                    doc = json.loads(raw.read_text())
                    x = pd.DataFrame(doc["forecasts"])
                    added = doc["added"]
                    pins = doc["inputs"]
                    generated = doc["prediction_utc"]
                    commit = "89a2257e9d74287263e3c45a4fc11875cbb4bf77"
                else:
                    raw = meta.parent / "predictions.csv"
                    assert (
                        sha(raw) == r["predictions"]
                        and sha(meta.parent / "slate.json") == r["slate"]
                    )
                    x = pd.read_csv(
                        raw,
                        usecols=[
                            "model_version",
                            "model_sha256",
                            "prediction_utc",
                            "scheduled_start_utc",
                            "train_cutoff_date",
                            "game_id",
                        ],
                    )
                    added = 0
                    pins = r["files"]
                    generated = x.prediction_utc.max()
                    commit = "a8b49f8740e79a7fb525dc90e78533151f127625"
                assert sha(f) == pins["data.csv"]
                assert (
                    pd.Timestamp(generated)
                    <= pd.Timestamp(r["recorded_utc"])
                    < pd.to_datetime(
                        x.scheduled_start_utc, utc=True, format="mixed"
                    ).min()
                )
                key = sha(raw)
                src = hashlib.sha256(
                    json.dumps(pins, sort_keys=True).encode()
                ).hexdigest()
                sources[src] = pins
                evidence = T / "out" / (s + ".json")
                prior = json.loads(evidence.read_text())
                assert (
                    prior["data"] == pins["data.csv"]
                    and prior["folds"] == pins["folds.json"]
                )
                cfg = [c for c in prior["config"] if c["model"] == "full"][-1]
                assert not cfg["rolling"]
                law = s + "-" + str(cfg["outer"]) + ".npz"
                assert pins[law] == sha(T / "out" / law)
                batches[key] = dict(
                    full_base_fit=dict(
                        archived_fit_metadata_sha256=sha(evidence),
                        training_examples=cfg["cal_start"],
                        calibration_pool=cfg["outer"] - cfg["cal_start"],
                        training_cutoff=cfg["train_end"],
                        calibration_from=cfg["cal_from"],
                        distribution_artifact_sha256=pins[law],
                        unique_history_games=len(h) + added,
                        features_used_training=[
                            "venue",
                            "multiscale_graph_margin_total",
                            "pace_or_shot_channels",
                            "latent_residual_state",
                            "rest",
                            "early_season",
                            "volatility",
                            "interactions",
                        ],
                    ),
                    release_id=src,
                    recorded_utc=r["recorded_utc"],
                    generated_utc=generated,
                    first_start=x.scheduled_start_utc.min(),
                    rows=len(x),
                    base_unique_games=len(h),
                    seasons_base=sorted(h.season.unique().tolist()),
                    append_games=added,
                    slate_sha256=r.get("slate"),
                    code_commit=commit,
                    source="paper" if paper else "prospective",
                    sport=s,
                )
                for v, z in x.groupby("model_version"):
                    assert z.model_sha256.nunique() == 1 and z.game_id.is_unique
                    feats = [
                        "neutral_site",
                        "rolling_margin_total",
                        "opponent_adjusted_channels",
                        "dynamic_residuals",
                        "rest",
                        "uncertainty",
                        "early_interactions",
                        "shot_and_xg_history" if s == "NHL" else "pace_history",
                    ]
                    if "kalman" in v:
                        feats = [
                            "sequential_team_state",
                            "neutral_site",
                            "conference",
                            "event_date",
                        ]
                    if "five" in v:
                        feats = ["five_on_five_xg_innovation", "open_p_home"]
                    if "gate" in v:
                        feats += [
                            "early",
                            "calibration_se",
                            "disagreement",
                            "volatility",
                            "absolute_open_gap",
                            "quality",
                            "open_p_home",
                        ]
                    if "informed" in v or "residual" in v:
                        feats += [
                            "open_p_home",
                            "open_spread_if_present",
                            "open_total_if_present",
                        ]
                    out.append(
                        dict(
                            experiment_id=v + "-" + key[:16],
                            model_version=v,
                            batch=key,
                            model_fingerprint=z.model_sha256.iloc[0],
                            features_inference_families=feats,
                            training_cutoff_history=str(
                                (
                                    z.history_through if paper else z.train_cutoff_date
                                ).max()
                            ),
                            inference_rows=len(z),
                            full_base_applies=(
                                "_full_" in v or "_informed_" in v or "_residual_" in v
                            ),
                        )
                    )
    return dict(
        status="PARTIAL_HISTORICAL_EVIDENCE",
        sources=sources,
        batches=batches,
        receipts=out,
        shared_fields=dict(
            model_artifact_hash=None,
            training_examples=None,
            features_generated=None,
            features_used_training=None,
            observations_processed=None,
            unique_historical_games=None,
            seasons_consumed=None,
            source_files_read=None,
            training_cutoff=None,
            evaluation_results=None,
            raw_warehouse_live_reads=0,
            exclusions=[
                "No protected results collected",
                "Source pins include replay dependencies. Exact historical reads, transformed feature selections, full fit lineage and serialized weights unavailable. Fingerprints cover version and source pins. History dates include state updates after coefficient fit.",
                "Live schedule and optional opening inputs captured in sealed batches. No independently recorded market fallback or per-field issue clocks.",
            ],
        ),
    )


if __name__ == "__main__":
    a = collect()
    print(
        len(a["batches"]),
        len(a["receipts"]),
        len(set(x["model_version"] for x in a["receipts"])),
    )
    dump(O / ("operational-" + now().replace(":", "") + ".json"), a)
