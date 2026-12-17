# Ensemble Research Workspace (`research/ensemble/`)

- **Purpose:** Combines independent out-of-fold / point-in-time predictions from `research/claude/predictions/`, `research/gemini/predictions/`, and `research/openai/predictions/` via `research/ensemble/blender.py` (`log_odds` or `linear` pooling).
- **Contract:** Every ensemble run must log `data_snapshot_hash`, component `experiment_id`s, and evaluate via `research.evaluation.evaluate_model_predictions` against Simple Elo, existing production model, contemporaneous no-vig market consensus, and retrospective closing lines.
