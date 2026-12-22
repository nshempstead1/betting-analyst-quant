"""Resume by stage only when inputs, source and artifacts still match."""

from experiments.cache import *
import subprocess, sys

files = (
    list(Path(".").glob("*/*.py"))
    + [D / s / f for s in SPEC for f in ["data.csv", "folds.json"]]
    + [Path(os.environ["Q"]), O / "legacy.py", O / "verify_audit_package.py"]
    + list((O.parent / "goalie").glob("*.json"))
    + list(
        Path(
            "/opt/quant-v2-independent-audit/quant-v2-independent-audit/market_snapshots"
        ).glob("*_market_snapshots.csv")
    )
)
version = hashlib.sha256("".join(sha(p) for p in sorted(files)).encode()).hexdigest()
for stage, artifacts in [
    ("cache", [s + ".npz" for s in SPEC]),
    ("sequential", ["sequential.csv"]),
    (
        "run",
        [s + ext for s in SPEC for ext in (".json", ".csv", "-laws.csv", "-lines.csv")],
    ),
    (
        "evaluate",
        [
            "moneyline.csv",
            "coverage.csv",
            "folds.csv",
            "diagnostics.csv",
            "lines.csv",
            "season.csv",
        ],
    ),
    ("export", ["opening.csv", "submission/experiment_manifest.json"]),
    ("check", ["submission/statistical_tests/corrected_backtest_summary.json"]),
    ("tests", []),
]:
    stop()
    checkpoint = O / (stage + ".checkpoint")

    def hashes():
        return {f: sha(O / f) for f in artifacts if (O / f).exists()}

    if (
        artifacts
        and checkpoint.exists()
        and json.loads(checkpoint.read_text()) == [version, hashes()]
        and len(hashes()) == len(artifacts)
    ):
        print("resuming beyond", stage)
        continue
    args = {
        "check": ["tests.check_submission"],
        "tests": ["unittest", "tests.test_prefix", "-v"],
    }.get(stage, ["experiments." + stage])
    print("starting", stage)
    subprocess.run([sys.executable, "-u", "-m", *args], check=True)
    checkpoint.write_text(json.dumps([version, hashes()]))
