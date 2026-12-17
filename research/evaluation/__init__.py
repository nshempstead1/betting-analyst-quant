"""Shared independent model evaluation framework for Gemini, Claude, and OpenAI."""

from research.evaluation.bias_reports import generate_bias_reports
from research.evaluation.features import build_point_in_time_game_features
from research.evaluation.framework import (
    HoldoutSplit,
    chronological_walk_forward_predict,
    create_frozen_holdout_split,
    default_logistic_ridge_model,
    evaluate_model_predictions,
    run_flagship_ncaab_benchmark,
)
from research.evaluation.metrics import (
    compute_brier_score,
    compute_calibration_curve_and_ece,
    compute_clv,
    compute_log_loss,
    compute_mae,
    compute_paper_roi_and_drawdown,
    paired_block_bootstrap_ci,
    summarize_predictions,
)

__all__ = [
    "HoldoutSplit",
    "build_point_in_time_game_features",
    "chronological_walk_forward_predict",
    "compute_brier_score",
    "compute_calibration_curve_and_ece",
    "compute_clv",
    "compute_log_loss",
    "compute_mae",
    "compute_paper_roi_and_drawdown",
    "create_frozen_holdout_split",
    "default_logistic_ridge_model",
    "evaluate_model_predictions",
    "generate_bias_reports",
    "paired_block_bootstrap_ci",
    "run_flagship_ncaab_benchmark",
    "summarize_predictions",
]
