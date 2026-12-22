"""Build public metadata from a specific immutable private experiment cohort."""

from inventory import *
from collections import Counter


def public():
    inv = json.loads((O / "inventory.json").read_text())
    receipts = []
    usage = {}
    replays = {}
    for p in sorted(O.glob("*-2026*/*.receipt.json")):
        r = json.loads(p.read_text())
        assert (
            sha(p.parent / (p.name.split(".")[0] + ".json")) == r["model_artifact_hash"]
        )
        assert r["inventory_sha256"] == sha(O / "inventory.json")
        for k, v in r["source_files_read"].items():
            if v["release_id"] == inv["release_id"]:
                assert inv["datasets"][k][:2] == [v["sha256"], v["rows"]]
                usage.setdefault(k, []).append(r["experiment_id"])
        if "shot_submodel" in r:
            r["shot_submodel"].pop("coefficients")
        r["receipt_sha256_private"] = sha(p)
        r["rows_retained_game_level"] = r["training_examples"] + r[
            "evaluation_results"
        ].get("n", r["evaluation_results"].get("consensus", {}).get("n", 0))
        r["stage"] = "historical_replay"
        r["live_inference"] = False
        receipts.append(r)
        replay = json.loads((p.parent / "replay.json").read_text())
        replay.pop("actual_input_files")
        replays[r["sport"]] = replay
    assert len({r["experiment_id"] for r in receipts}) == len(receipts) == 15
    reasons = {}
    for k, (_, n, c, cl, _) in inv["datasets"].items():
        sport, table, source, season = k.split("|")
        if k in usage:
            reason = "read"
        elif cl == "VENDOR_DERIVED":
            reason = "vendor_quarantine"
        elif source in [
            "sdv_espn_schedules",
            "sdv_espn_pbp",
            "moneypuck_shots",
            "nflverse_pbp",
        ]:
            reason = "outside_cohort"
        elif table in [
            "rosters_and_transfers",
            "availability_and_injuries",
            "player_appearances",
        ]:
            reason = "no_validated_asof_player_channel"
        elif table == "schedules_and_venues":
            reason = "no_venue_channel"
        else:
            reason = "alternate_or_unused_source"
        reasons[k] = reason
    stats = {
        k: [
            list(reasons.values()).count(k),
            sum(inv["datasets"][j][1] for j, v in reasons.items() if v == k),
        ]
        for k in set(reasons.values())
    }
    print(stats)
    d = O / "public"
    d.mkdir(exist_ok=True)
    for name, obj in [
        ("inventory", inv),
        ("disposition", dict(usage=usage, reason=reasons, summary=stats)),
        ("runs", receipts),
        ("replay", replays),
        ("movement", json.loads((O / "movement.json").read_text())),
        (
            "operational",
            json.loads(sorted(O.glob("operational-*.json"))[-1].read_text()),
        ),
    ]:
        raw = json.dumps(obj)
        for token in [
            "/opt/",
            "/root/",
            'scheduled_start_utc":',
            '"home_score":',
            '"p_home":',
            '"coefficients":',
            '"weights":',
            '"home_team":',
        ]:
            assert token not in raw, token
        dump(d / (name + ".json"), obj)
    assert sha(d / "inventory.json") == sha(O / "inventory.json")


if __name__ == "__main__":
    public()
