from grade import *
from tempfile import TemporaryDirectory

with TemporaryDirectory(dir=store) as d:
    p = Path(d)
    for scan in sorted((store / "scans").glob("*.json")):
        for x in verified(scan)["evaluations"]:
            if not eligible(x):
                continue
            # Replay identity and immutable ledger writes offline without minting new issues.
            i = identity(x)
            r = verified(store / "issues" / (i + ".json"))
            if not (p / "issues" / (i + ".json")).exists():
                persist(p / "issues" / (i + ".json"), r)
            assert not issue(x, p)
            assert not issue(x, p)
            assert verified(p / "issues" / (i + ".json"))["issue_utc"] == r["issue_utc"]
    n = len(list((p / "issues").glob("*.json")))
    assert n
    persist(p / "changes" / i / "test.json", dict(state="WITHDRAWN", issuance_id=i))
    assert verified(p / "issues" / (i + ".json"))["issue_utc"] == r[
        "issue_utc"
    ] and n == len(list((p / "issues").glob("*.json")))
    print(n, "unique identities, replay adds zero, withdrawal retained")
for market, line, h, a in [
    ("ML", None, 2, 3),
    ("TOTAL", 4, 2, 3),
    ("SPREAD", -1, 2, 4),
]:
    x = dict(market=market, line=line, side="YES")
    assert grade(x, h, a) == "WIN" and grade(x, h, a, True) == "VOID"
    x.update(side="NO", line=1 if market == "SPREAD" else line)
    assert grade(x, h, a) == "LOSS"
assert grade(dict(market="TOTAL", side="YES", line=5), 2, 3) == "PUSH"
assert grade(dict(market="SPREAD", side="NO", line=1), 2, 3) == "PUSH"
print("grade fixtures passed")
