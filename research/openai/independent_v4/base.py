from pathlib import Path
import os, json, time, hashlib, datetime

O = Path(os.environ["O"])
I = O.parent / "inputs"
T = O.parent.parent / "openai-independent-v3"


def stop():
    if Path("/opt/quant-lab-v2/state/STOP").exists():
        raise SystemExit("STOP")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path, x):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, allow_nan=False))
    tmp.replace(path)
