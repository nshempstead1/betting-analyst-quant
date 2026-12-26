"""Round-2 features must be strictly chronological: zero lookahead, zero same-game leakage."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from betting_analyst.r2_features import FAMILIES, add_r2_features, family_columns

SNAP = Path("/opt/quant-lab-v2/data/immutable/snapshot_2026-12-15")


def make_df(n_days: int = 120, n_teams: int = 8, seed: int = 0, with_ftr: bool = True, double_header: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(n_teams)]
    rows, gid = [], 0
    for d in range(n_days):
        date = pd.Timestamp("2025-11-01") + pd.Timedelta(days=d)
        order = rng.permutation(teams)
        for i in range(0, n_teams - 1, 2):
            if rng.random() < 0.6:
                continue
            gid += 1
            h, a = order[i], order[i + 1]
            hs, as_ = float(rng.integers(60, 120)), float(rng.integers(60, 120))
            rows.append({"game_id": gid, "game_date": date, "home_team": h, "away_team": a, "home_score": hs, "away_score": as_})
    df = pd.DataFrame(rows)
    if double_header:  # T0 plays two games on one (otherwise empty) date, after everything else
        day = df["game_date"].max() + pd.Timedelta(days=5)
        extra = pd.DataFrame([
            {"game_id": 10_001, "game_date": day, "home_team": "T0", "away_team": "T6", "home_score": 99.0, "away_score": 77.0},
            {"game_id": 10_002, "game_date": day, "home_team": "T0", "away_team": "T7", "home_score": 88.0, "away_score": 91.0},
        ])
        df = pd.concat([df, extra], ignore_index=True)
    n = len(df)
    df["margin_home"] = df["home_score"] - df["away_score"]
    df["total_points"] = df["home_score"] + df["away_score"]
    df["actual_pace"] = rng.normal(100, 5, n)
    df["neutral_site"] = (rng.random(n) < 0.1).astype(int)
    for c in ("home_pace_ewma", "away_pace_ewma", "home_ortg_ewma", "away_ortg_ewma", "home_fg3a_rate_ewma", "away_fg3a_rate_ewma",
              "home_opp_efg_pct_ewma", "away_opp_efg_pct_ewma", "home_ftr_ewma", "away_ftr_ewma", "ridge_margin_home"):
        df[c] = rng.normal(1.0, 0.1, n)
    df["home_rest_days"] = rng.integers(0, 6, n).astype(float)
    df["away_rest_days"] = rng.integers(0, 6, n).astype(float)
    if with_ftr:
        df["ftr_h"], df["ftr_a"] = rng.normal(0.33, 0.05, n), rng.normal(0.33, 0.05, n)
    return df.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def r2_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("r2_")]


def assert_same(a: pd.DataFrame, b: pd.DataFrame, cols: list[str], msg: str = "") -> None:
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True), check_exact=True, obj=msg or "features")


class NoLookaheadTests(unittest.TestCase):
    def test_future_games_never_change_earlier_features(self) -> None:
        df = make_df()
        full = add_r2_features(df, "NCAAB")
        cols = r2_cols(full)
        for cut in (30, 60, 90):
            cutoff = df["game_date"].min() + pd.Timedelta(days=cut)
            part_in = df[df["game_date"] <= cutoff]
            part = add_r2_features(part_in, "NCAAB")
            assert_same(full[full["game_date"] <= cutoff], part, cols, f"cut={cut}")

    def test_future_games_never_change_earlier_features_nba_path(self) -> None:
        df = make_df(with_ftr=False, seed=3)
        full = add_r2_features(df, "NBA")
        cutoff = df["game_date"].min() + pd.Timedelta(days=70)
        part = add_r2_features(df[df["game_date"] <= cutoff], "NBA")
        assert_same(full[full["game_date"] <= cutoff], part, r2_cols(full))
        self.assertNotIn("r2_home_def_ftr", full.columns)  # no per-game FTR in NBA data -> not fabricated

    def test_own_outcome_never_changes_own_features(self) -> None:
        df = make_df()
        base = add_r2_features(df, "NCAAB")
        cols = r2_cols(base)
        for pos in (40, 80, len(df) - 5):
            d2 = df.copy()
            d2.loc[pos, ["home_score", "away_score"]] = [150.0, 40.0]
            d2.loc[pos, "margin_home"] = 110.0
            d2.loc[pos, "total_points"] = 190.0
            d2.loc[pos, "actual_pace"] = 140.0
            d2.loc[pos, "ftr_h"], d2.loc[pos, "ftr_a"] = 0.9, 0.9
            pert = add_r2_features(d2, "NCAAB")
            row_b, row_p = base.loc[[pos], cols], pert.loc[[pos], cols]
            assert_same(row_b, row_p, cols, f"own outcome at row {pos}")
            # ...and every game on or before that date is untouched too
            day = df.loc[pos, "game_date"]
            assert_same(base[base["game_date"] <= day], pert[pert["game_date"] <= day], cols, f"same-day/prior rows at {pos}")

    def test_same_day_double_header_does_not_see_the_first_game(self) -> None:
        df = make_df(double_header=True)
        base = add_r2_features(df, "NCAAB")
        cols = r2_cols(base)
        both = base["game_id"].isin([10_001, 10_002])
        self.assertEqual(int(both.sum()), 2)
        d2 = df.copy()
        d2.loc[d2["game_id"] == 10_001, ["home_score", "away_score"]] = [150.0, 40.0]
        d2["margin_home"], d2["total_points"] = d2["home_score"] - d2["away_score"], d2["home_score"] + d2["away_score"]
        d2.loc[d2["game_id"] == 10_001, "actual_pace"] = 140.0
        pert = add_r2_features(d2, "NCAAB")
        # The second same-day game must not see the first one (and vice versa): features identical.
        assert_same(base[both].sort_values("game_id"), pert[pert["game_id"].isin([10_001, 10_002])].sort_values("game_id"), cols)
        # Sanity: the very next day's game for T0 DOES see both, so the perturbation is detectable.
        nxt = df.iloc[[-1]].copy()
        nxt["game_id"], nxt["game_date"] = 10_003, nxt["game_date"] + pd.Timedelta(days=1)
        nxt["home_team"], nxt["away_team"] = "T0", "T5"
        b2 = add_r2_features(pd.concat([df, nxt], ignore_index=True), "NCAAB")
        p2 = add_r2_features(pd.concat([d2, nxt], ignore_index=True), "NCAAB")
        r_b, r_p = b2[b2["game_id"] == 10_003].iloc[0], p2[p2["game_id"] == 10_003].iloc[0]
        self.assertNotEqual(r_b["r2_home_tot_std"], r_p["r2_home_tot_std"])


@unittest.skipUnless((SNAP / "nba_games.csv").exists(), "dev snapshot not available")
class RealSnapshotLeakageTests(unittest.TestCase):
    def _check(self, sport: str) -> None:
        df = pd.read_csv(SNAP / f"{sport.lower()}_games.csv", parse_dates=["game_date"]).sort_values(["game_date", "game_id"]).reset_index(drop=True)
        full = add_r2_features(df, sport)
        cols = r2_cols(full)
        for frac in (0.35, 0.7):
            cutoff = df["game_date"].iloc[int(len(df) * frac)]
            part = add_r2_features(df[df["game_date"] <= cutoff], sport)
            assert_same(full[full["game_date"] <= cutoff], part, cols, f"{sport} cut {cutoff.date()}")

    def test_nba_future_invariance(self) -> None:
        self._check("NBA")

    def test_ncaab_future_invariance(self) -> None:
        self._check("NCAAB")


class ValuesAndShapeTests(unittest.TestCase):
    def test_schedule_density_and_streaks_on_a_handmade_schedule(self) -> None:
        # Team A: home d0, away d2, away d3, away d4, home d20
        dates = ["2025-11-01", "2025-11-03", "2025-11-04", "2025-11-05", "2025-11-21"]
        games = [("A", "X"), ("Y", "A"), ("Z", "A"), ("W", "A"), ("A", "V")]
        df = pd.DataFrame({
            "game_id": range(1, 6), "game_date": pd.to_datetime(dates),
            "home_team": [g[0] for g in games], "away_team": [g[1] for g in games],
            "home_score": 100.0, "away_score": 90.0, "margin_home": 10.0, "total_points": 190.0, "actual_pace": 100.0,
            "neutral_site": 0,
        })
        out = add_r2_features(df, "NBA")
        a_games7 = [out.loc[0, "r2_games7_home"], out.loc[1, "r2_games7_away"], out.loc[2, "r2_games7_away"], out.loc[3, "r2_games7_away"], out.loc[4, "r2_games7_home"]]
        self.assertEqual(a_games7, [0.0, 1.0, 2.0, 3.0, 0.0])  # d20 game: nothing in prior 7 days
        self.assertEqual([out.loc[i, "r2_road_streak_away"] for i in (1, 2, 3)], [0.0, 1.0, 2.0])
        self.assertEqual(out.loc[4, "r2_home_stand_home"], 0.0)  # last game before was away

    def test_families_present_and_finite_after_warmup(self) -> None:
        out = add_r2_features(make_df(n_days=200), "NCAAB")
        late = out.iloc[len(out) // 2:]
        for fam, cols in FAMILIES.items():
            for c in cols:
                self.assertIn(c, out.columns, (fam, c))
                self.assertTrue(np.isfinite(late[c].to_numpy(dtype=float)).mean() > 0.9, c)
        self.assertEqual(family_columns("NBA", ["P", "T"]), FAMILIES["P"] + FAMILIES["T"])

    def test_rejects_other_sports_and_missing_columns(self) -> None:
        with self.assertRaises(ValueError):
            add_r2_features(make_df(), "NFL")
        with self.assertRaises(ValueError):
            add_r2_features(make_df().drop(columns=["actual_pace"]), "NBA")

    def test_input_frame_is_not_mutated(self) -> None:
        df = make_df()
        before = df.copy()
        add_r2_features(df, "NCAAB")
        pd.testing.assert_frame_equal(df, before)


class ChallengerConfigTests(unittest.TestCase):
    """Challenger configs must be base + new r2 columns only, and must not collide with real configs."""

    ROOT = Path(__file__).resolve().parents[1]

    def test_each_challenger_is_its_base_plus_only_r2_columns(self) -> None:
        import json

        files = sorted((self.ROOT / "configs" / "challengers" / "r2").glob("*.json"))
        self.assertGreaterEqual(len(files), 10)
        real_versions = {json.loads(f.read_text())["model_version"] for f in (self.ROOT / "configs" / "models").glob("*.json") if f.name != "INCUMBENT_FREEZE.json"}
        seen: set[str] = set()
        for f in files:
            c = json.loads(f.read_text())
            self.assertNotIn(c["model_version"], real_versions, f.name)  # never shadows a real config
            self.assertNotIn(c["model_version"], seen)
            seen.add(c["model_version"])
            base = json.loads((self.ROOT / "configs" / "models" / f"{c['r2']['base']}.json").read_text())
            added = c["features"][len(base["features"]):]
            self.assertEqual(c["features"][: len(base["features"])], base["features"], f.name)
            self.assertEqual(added, c["r2"]["columns"], f.name)
            self.assertTrue(all(col.startswith("r2_") for col in added), f.name)
            # Model-defining sections only. `paper_trading` (live filter thresholds) is deliberately not compared: main has since
            # loosened some of those thresholds, which does not change the model these challengers were benchmarked against.
            for k in ("elo", "ridge", "simulation"):
                self.assertEqual(c.get(k), base.get(k), (f.name, k))
            self.assertEqual(c["ensemble"], base["ensemble"], f.name)  # hyper-parameters untouched: only the feature set differs


if __name__ == "__main__":
    unittest.main()
