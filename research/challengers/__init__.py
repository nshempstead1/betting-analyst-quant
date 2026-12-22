"""Independent Challenger Model Architectures (Phase 4 — Quant V2 Audit).

Each provider implements a genuinely distinct mathematical paradigm against shared,
strictly point-in-time historical datasets with zero look-ahead leakage:

- Antigravity (frozen baseline): ConfigurableEnsemble (Elo + Ridge + XGB/HGB + 3-Sig Kalman + MC)
- Claude: Empirical-Bayes Hierarchical Partial-Pooling + Student-t / Skellam Joint Score Posterior
- OpenAI/Codex: Sequential 2D Multivariate Kalman State-Space Filter ([off, def] + dynamic covariance)
- Gemini: Opening-Market-Anchored Microstructure Residual Spline-GAM (with pure Spline-GAM fallback)
"""
from __future__ import annotations

from research.challengers.claude_bayesian_hierarchical import ClaudeBayesianHierarchicalModel
from research.challengers.gemini_market_microstructure import GeminiMicrostructureModel
from research.challengers.openai_statespace_kalman import OpenAIStateSpaceModel

__all__ = [
    "ClaudeBayesianHierarchicalModel",
    "OpenAIStateSpaceModel",
    "GeminiMicrostructureModel",
]
