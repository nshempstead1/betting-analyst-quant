"""ODDS-2526-01. Linux server custodian only. No paid calls or daemon changes.

Run with python3 -I -S. With no option, check dedicated files, writing nothing.
With --install, use an echo-free controlling terminal only if a key is needed.
No key in arguments, environment, shell expansion, output, or another process.
"""
import getpass
import http.client
import json
import os
import re
import resource
import stat
import sys
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

RESEARCH = Path("/etc/quant-v2-odds-research.env")
EXISTING = Path("/etc/polymarket-quant-odds.env")
NAME = "THE_ODDS_API_KEY"
LIMIT = 5_000_000
FULL_RUN_MAX = 900_000


def valid(value):
    return bool(re.fullmatch(r"[a-zA-Z0-9_-]{16,128}", value))


def read_key(path):
    # Only dedicated files. Never source shell code, follow links or read .env.
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if (not stat.S_ISREG(st.st_mode) or st.st_nlink != 1
                or st.st_size > 8192 or stat.S_IMODE(st.st_mode) not in (0o400, 0o600)
                or (path == RESEARCH and (st.st_uid, st.st_gid) != (0, 0))):
            raise ValueError
        lines = f.read(8193).decode("ascii").splitlines()
    matches = [line.split("=", 1)[1].strip() for line in lines
               if re.match(r"^\s*" + NAME + r"\s*=", line)]
    if len(matches) == 1 and len(matches[0]) > 1 and matches[0][0] in ("'", '"') and matches[0][-1] == matches[0][0]:
        matches[0] = matches[0][1:-1]
    if len(matches) != 1 or not valid(matches[0]):
        raise ValueError
    return matches[0]


def probe(key):
    # Do not follow redirects, inherit proxy URLs or log exception details.
    conn = http.client.HTTPSConnection("api.the-odds-api.com", timeout=15)
    try:
        conn.request("GET", "/v4/sports?" + urlencode({"apiKey": key}))
        r = conn.getresponse()
        if r.status != 200:
            return {"http": r.status}
        quota = {"http": 200}
        for k in ("used", "remaining", "last"):
            v = r.getheader("x-requests-" + k, "")
            if not re.fullmatch(r"[0-9]{1,9}", v):
                raise ValueError
            quota[k] = int(v)
        return quota
    finally:
        conn.close()


def classify(q):
    if q["http"] in (401, 403):
        return "KEY_REQUIRED"
    if q["http"] != 200 or q["last"] != 0:
        return "CHECK_FAILED"
    if q["remaining"] + q["used"] != LIMIT:
        return "KEY_REQUIRED"
    if q["remaining"] < FULL_RUN_MAX:
        return "QUOTA_REVIEW"
    return "READY_5M"


def emit(status, source, q=None):
    print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),
                          status=status, source=source, **(q or {}))), flush=True)


def new_file(key):
    if not valid(key):
        raise ValueError
    # Link a fully synced private inode into place. Never replace an existing file.
    fd, tmp = tempfile.mkstemp(dir=str(RESEARCH.parent), prefix=".odds-install-")
    try:
        with os.fdopen(fd, "wb") as out:
            os.fchmod(out.fileno(), 0o600)
            out.write((NAME + "=" + key + "\n").encode("ascii"))
            out.flush()
            os.fsync(out.fileno())
        os.link(tmp, RESEARCH)
    finally:
        os.unlink(tmp)


def run(install=False):
    for path, label in ((RESEARCH, "research"), (EXISTING, "existing")):
        key = read_key(path)
        if key is None:
            continue
        q = probe(key)
        status = classify(q)
        emit(status, label, q)
        if status == "READY_5M":
            return 0
        if path == RESEARCH or status != "KEY_REQUIRED":
            return 2
    if not install:
        if not EXISTING.exists():
            emit("KEY_REQUIRED", "none")
        return 2
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        with open("/dev/tty", "w") as tty:
            if not tty.isatty():
                raise ValueError
            key = getpass.getpass("Paste The Odds API 5M key (hidden), then Enter: ", stream=tty).strip()
    if not valid(key):
        emit("INVALID_FORMAT", "input")
        return 2
    q = probe(key)
    status = classify(q)
    if status != "READY_5M":
        emit(status, "input", q)
        return 2
    new_file(key)
    if read_key(RESEARCH) != key:
        raise ValueError
    emit(status, "research", q)
    return 0


def main():
    if sys.argv[1:] not in ([], ["--install"]) or os.geteuid() != 0:
        emit("EXPECTED_ROOT_CHECK_OR_INSTALL", "local")
        return 2
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.umask(0o077)
        return run(bool(sys.argv[1:]))
    except (Exception, KeyboardInterrupt):
        emit("CHECK_FAILED", "verify_terminal_permissions_or_network")
        return 2


if __name__ == "__main__":
    sys.exit(main())
