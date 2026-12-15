"""Verify the isolated Round 1 experiment and its actual evaluator settings."""
import math
import unittest
from pathlib import Path

from betting_analyst.model_lab import (
    ConfigurableEnsemble, evaluate_config_walk_forward, load_model_config,
)
from research.quant_lab.ncaaf_lab import evaluate_ncaaf_config
from research.quant_lab.seed_round1 import INCUMBENT_MAP, ROUND1_SCHEDULE
from test_all import _make_synthetic_sport_df

ROOT = Path(__file__).resolve().parents[1]
PROVIDER = ROOT / "research/providers/openai"


class OpenAIRoundOne(unittest.TestCase):
    def test_scheduled_models_change_only_tree_shrinkage(self):
        sports = {s for _, _, s, p in ROUND1_SCHEDULE if p == "openai"}
        manifest = load_model_config(PROVIDER / "provider_manifest.json")
        self.assertEqual(set(manifest["sports"]), sports)
        for sport in sports:
            with self.subTest(sport=sport):
                base = load_model_config(ROOT / INCUMBENT_MAP[sport][1])
                cfg = load_model_config(PROVIDER / sport.lower() / "challenger_v1.json")
                self.assertEqual(cfg["model_version"], f"openai_{sport.lower()}_r1_v1")
                old, new = ConfigurableEnsemble(base), ConfigurableEnsemble(cfg)
                for attr in ("win_xgb", "margin_xgb", "total_xgb"):
                    before = getattr(old, attr).steps[-1][1].reg_lambda
                    after = getattr(new, attr).steps[-1][1].reg_lambda
                    self.assertEqual(after, 2 * before)
                base.pop("paper_trading", None)
                base.update(description=cfg["description"], model_version=cfg["model_version"])
                base["ensemble"]["xgb_reg_lambda"] = cfg["ensemble"]["xgb_reg_lambda"]
                self.assertEqual(base, cfg)

    def test_synthetic_walk_forward(self):
        # College sports use synthetic fixtures from the corresponding pro sport.
        for sport in INCUMBENT_MAP:
            with self.subTest(sport=sport):
                fixture = {"NCAAF": "NFL", "NCAAB": "NBA"}.get(sport, sport)
                games = _make_synthetic_sport_df(fixture, n_games=340)
                cfg = load_model_config(PROVIDER / sport.lower() / "challenger_v1.json")
                evaluator = evaluate_ncaaf_config if sport == "NCAAF" else evaluate_config_walk_forward
                result = evaluator(games, cfg, mc_sims_per_game=100)
                self.assertGreater(result["oos_eval_games"], 0)
                metrics = result["models"]["final_ml_plus_mc_hybrid"]
                for key in ("log_loss", "brier", "ece"):
                    self.assertTrue(math.isfinite(metrics[key]))
