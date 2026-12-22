"""Bounded private handoff. Only read the exact approved research folder."""

import os, subprocess, sys, time, datetime, json, hashlib
from pathlib import Path

root = Path("/opt/quant-lab-v2")
folder = root / "data/immutable/kenpom_asof/codex_v4"
manifest = folder / "manifest.json"
target = Path(os.environ["O"]) / "kp"


def status(value):
    dest = target / "handoff.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(
        json.dumps(
            {
                "state": value,
                "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
        )
    )
    temp.replace(dest)


def main():
    os.umask(0o077)
    deadline = time.monotonic() + 7 * 86400
    previous = None
    status("waiting_for_central_validation")
    while time.monotonic() < deadline:
        if (root / "state/STOP").exists():
            status("stopped")
            return
        try:
            if folder.resolve() != folder or any(
                p.is_symlink() for p in [manifest, folder / "ratings.csv"]
            ):
                raise ValueError
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            if digest != previous:
                from archive import load
                import csv

                dates = {}
                with (
                    target.parent.parent.parent
                    / "openai-independent-v3/dev/NCAAB/data.csv"
                ).open() as f:
                    for r in csv.DictReader(f):
                        s = int(r["season"])
                        dates[s] = min(
                            dates.get(s, datetime.date.max),
                            datetime.date.fromisoformat(r["game_date"]),
                        )
                checked = load(manifest, dates)
                if not checked.daily or not checked.pre:
                    raise ValueError
                status("running")
                previous = digest
                with (target / "private_fit.log").open("a") as log:
                    p = subprocess.run(
                        ["bash", "run.sh", "study.py", "private", str(manifest)],
                        stdout=log,
                        stderr=log,
                    )
                if p.returncode == 0:
                    status("private_fit_complete")
                    return
                status("fit_blocked_awaiting_revised_manifest")
        except FileNotFoundError:
            status("waiting_for_central_validation")
        except (ValueError, OSError, TypeError, KeyError, IndexError, OverflowError):
            status("unverified_or_incomplete")
        time.sleep(120)
    status("finished_waiting")


if __name__ == "__main__":
    main()
