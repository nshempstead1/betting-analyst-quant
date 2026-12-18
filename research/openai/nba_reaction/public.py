import json
import time
import urllib.parse as up
import urllib.request as ur
from pathlib import Path


def fetch(path, **params):
    if Path("/opt/quant-lab-v2/state/STOP").exists():
        raise SystemExit
    url = (
        "https://external-api.kalshi.com/trade-api/v2/"
        + path
        + "?"
        + up.urlencode(params)
    )
    for k in range(4):
        time.sleep(0.4 * 2**k)
        try:
            return json.load(ur.urlopen(url, timeout=20))
        except Exception:
            if k == 3:
                raise
