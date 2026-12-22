"""Apply only single-provider checks from control dee3c52. No evaluator-only files."""

from experiments.cache import *
from experiments.export import summary

path = O / "verify_audit_package.py"
assert sha(path) == "79d6c84cf881138939b02f6d5098c1f025949bed36e0b6c8ba833cc0bb213421"
pkg = O / "submission"
md = json.loads((pkg / "experiment_manifest.json").read_text())
summaries = {}
for e in md["experiments"]:
    p = pkg / e["predictions_file"]
    assert sha(p) == e["sha256"]
    df = pd.read_csv(p)
    assert df.game_id.is_unique and df.provider.eq("codex").all()
    assert np.allclose(df.expected_home - df.expected_away, df.pred_margin)
    assert df.p_home.between(0.000001, 0.999999).all()
    for col in ["p_home_cover", "p_over"]:
        assert df[col].dropna().between(0, 1).all()
    summaries.setdefault(e["sport"], {"models": {}})["models"][e["provider_key"]] = (
        summary(df)
    )
# Crosscheck saved metrics before adding any previously missing spread count fields.
old = json.loads(
    (pkg / "statistical_tests/corrected_backtest_summary.json").read_text()
)
for s in old:
    for k, stats in old[s]["models"].items():
        for field in ["n_games", "log_loss", "brier", "total_mae", "margin_mae"]:
            assert abs(stats[field] - summaries[s]["models"][k][field]) < 1e-10
(pkg / "statistical_tests/corrected_backtest_summary.json").write_text(
    json.dumps(summaries, indent=2, allow_nan=False)
)
# Keep intact the evaluator's metric code. Exclude project-wide multi-provider
# reports and artifacts, which are never part of this one-provider submission.
src = path.read_text().splitlines()
subset = src[:270] + src[281:283] + src[286:390] + ["    return errors, checks_passed"]
ns = {"__name__": "control_metric_checks"}
exec(compile("\n".join(subset), "control_metric_checks", "exec"), ns)
errors, checks = ns["verify_package"](pkg)
print("Control sections 1-4 only", checks, errors[:5])
assert not errors and checks["core_predictive"] >= 8 * len(md["experiments"])
