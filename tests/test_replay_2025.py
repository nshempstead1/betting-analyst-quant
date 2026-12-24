"""Regression tests for Calendar Year 2025 Historical Replay Engine (DEC-024)."""

from __future__ import annotations

import unittest
import numpy as np

from betting_analyst.replay_2025.universe_and_prices import (
    _et_date_time_to_utc,
    _extract_book_quote,
    american_pair_to_novig,
    american_to_decimal,
)
from betting_analyst.replay_2025.timing_contract import validate_decision_time
from betting_analyst.replay_2025.evaluate_2025_replay import (
    _game_clustered_roi_ci,
    _max_drawdown,
    _spread_probs,
    _total_probs,
)


class TestReplay2025Integrity(unittest.TestCase):
    def test_american_odds_and_zero_double_vig(self) -> None:
        self.assertAlmostEqual(american_to_decimal(-110), 1.9090909, places=5)
        self.assertAlmostEqual(american_to_decimal(+150), 2.5, places=5)
        self.assertIsNone(american_to_decimal(0))
        self.assertIsNone(american_to_decimal(50))
        # -110/-110 no-vig is exactly 0.50; EV at p=0.50 against -110 is strictly negative (-4.55%)
        p_nv = american_pair_to_novig(-110, -110)
        self.assertAlmostEqual(p_nv, 0.5, places=6)
        dec = american_to_decimal(-110)
        ev_at_50 = 0.5 * (dec - 1.0) - 0.5
        self.assertAlmostEqual(ev_at_50, -0.0454545, places=5)

    def test_strict_no_close_for_open_substitution(self) -> None:
        # Only `close` exists; requesting `open` MUST return all None (never substitute close!)
        odds_only_close = [{"book": "DK", "close": {"ml_home": -130, "ml_away": 110, "spread": -2.5, "total": 45.5}}]
        q_open = _extract_book_quote(odds_only_close, "open")
        self.assertIsNone(q_open["ml_home"])
        self.assertIsNone(q_open["spread_home"])
        self.assertIsNone(q_open["total_line"])
        q_close = _extract_book_quote(odds_only_close, "close")
        self.assertEqual(q_close["ml_home"], -130.0)
        self.assertEqual(q_close["spread_home"], -2.5)

    def test_integer_push_probability_and_half_point_zero_push(self) -> None:
        # Half-point spread -3.5 -> exact 0 push probability, p_home + p_away = 1.0
        ph, pa, pp = _spread_probs(3.5, 10.0, -3.5)
        self.assertAlmostEqual(pp, 0.0, places=6)
        self.assertAlmostEqual(ph, 0.5, places=5)
        self.assertAlmostEqual(ph + pa, 1.0, places=6)

        # Integer spread -3.0 with pred_margin = +3.0 -> symmetric p_home == p_away and p_push > 0
        ph_i, pa_i, pp_i = _spread_probs(3.0, 10.0, -3.0)
        self.assertGreater(pp_i, 0.03)
        self.assertAlmostEqual(ph_i, pa_i, places=6)
        self.assertAlmostEqual(ph_i + pa_i + pp_i, 1.0, places=6)

        # Integer total 45.0 with pred_total = 45.0 -> symmetric over/under and non-zero push
        po, pu, pt = _total_probs(45.0, 10.0, 45.0)
        self.assertGreater(pt, 0.03)
        self.assertAlmostEqual(po, pu, places=6)
        self.assertAlmostEqual(po + pu + pt, 1.0, places=6)

    def test_max_drawdown_and_game_clustered_ci(self) -> None:
        # Equity path: +2, +1, -2, -3, +1 -> peak +3, trough -2 => max DD = 5.0
        dd = _max_drawdown(np.array([2.0, 1.0, -2.0, -3.0, 1.0]))
        self.assertAlmostEqual(dd, 5.0, places=6)

        gids = np.array([f"g{i // 2}" for i in range(40)])
        pnls = np.array([0.9 if i % 2 == 0 else -1.0 for i in range(40)])
        stakes = np.ones(40)
        lo, hi = _game_clustered_roi_ci(gids, pnls, stakes, n_boot=200, seed=7)
        self.assertTrue(np.isfinite(lo) and np.isfinite(hi) and lo <= hi)

    def test_nfl_et_to_utc_conversion(self) -> None:
        # Winter EST (UTC-5): 13:00 ET -> 18:00Z
        self.assertEqual(_et_date_time_to_utc("2025-11-16", "13:00"), "2025-11-16T18:00:00Z")
        # Early-season EDT (UTC-4): 13:00 ET -> 17:00Z
        self.assertEqual(_et_date_time_to_utc("2025-09-14", "13:00"), "2025-09-14T17:00:00Z")

    def test_timing_contract_valid_verified_decision_time(self) -> None:
        rec = validate_decision_time(
            sport="NFL",
            game_id="2025_10_BUF_KC",
            model_version="ag_v4_2_fundamental",
            price_regime="CONSENSUS_DLAB_T24H",
            quote_source="dlab_v2/pregame_odds_line_movement",
            scheduled_start_utc="2025-11-16T18:00:00Z",
            quote_timestamp_utc="2025-11-15T16:30:00Z",  # 90m before T-24h decision (fresh!)
            observation_timestamp_utc="2025-11-15T16:31:00Z",
            train_label_cutoff_utc="2025-11-12T05:00:00Z",
            calibration_cutoff_utc="2025-11-13T05:00:00Z",
            max_feature_availability_utc="2025-11-12T05:00:00Z",
        )
        self.assertEqual(rec.timing_classification, "VERIFIED_DECISION_TIME")
        self.assertTrue(rec.validated_for_profitability)
        self.assertAlmostEqual(rec.quote_age_minutes, 90.0, places=2)

    def test_timing_contract_rejects_later_features(self) -> None:
        rec = validate_decision_time(
            sport="NFL",
            game_id="2025_10_BUF_KC",
            model_version="ag_v4_2_enhanced",
            price_regime="CONSENSUS_DLAB_T24H",
            quote_source="dlab_v2",
            scheduled_start_utc="2025-11-16T18:00:00Z",
            quote_timestamp_utc="2025-11-15T17:00:00Z",
            train_label_cutoff_utc="2025-11-12T05:00:00Z",
            max_feature_availability_utc="2025-11-16T16:30:00Z",  # Sunday inactives after Saturday T-24h!
        )
        self.assertEqual(rec.timing_classification, "FEATURE_AFTER_DECISION_REJECTED")
        self.assertFalse(rec.validated_for_profitability)

    def test_timing_contract_flags_unavailable_opening_timestamp(self) -> None:
        rec = validate_decision_time(
            sport="NBA",
            game_id="401700001",
            model_version="ag_v4_1_fundamental_v4.1",
            price_regime="SPORTSBOOK_OPEN_SIM",
            quote_source="past_close_odds_nba.jsonl (open)",
            scheduled_start_utc="2025-02-10T00:00:00Z",
            quote_timestamp_utc=None,
            train_label_cutoff_utc="2025-02-09T06:00:00Z",
            max_feature_availability_utc="2025-02-09T06:00:00Z",
        )
        self.assertEqual(rec.timing_classification, "UNVERIFIED_OPEN_TIMING")
        self.assertFalse(rec.validated_for_profitability)

    def test_timing_contract_rejects_later_trained_weights(self) -> None:
        rec = validate_decision_time(
            sport="NCAAB",
            game_id="401712345",
            model_version="codex_u02_live_2026",
            price_regime="CONSENSUS_DLAB_T60M",
            quote_source="dlab_v2",
            scheduled_start_utc="2025-11-20T00:00:00Z",
            quote_timestamp_utc="2025-11-19T22:50:00Z",
            train_label_cutoff_utc="2026-04-01T00:00:00Z",  # Trained into 2026!
            max_feature_availability_utc="2025-11-19T06:00:00Z",
        )
        self.assertEqual(rec.timing_classification, "LATER_TRAINED_WEIGHTS_REJECTED")
        self.assertFalse(rec.validated_for_profitability)

    def test_timing_contract_rejects_revised_data(self) -> None:
        rec = validate_decision_time(
            sport="NBA",
            game_id="401700002",
            model_version="exploratory_proj",
            price_regime="CONSENSUS_DLAB_T60M",
            quote_source="dlab_v2",
            scheduled_start_utc="2025-11-20T00:00:00Z",
            quote_timestamp_utc="2025-11-19T22:45:00Z",
            train_label_cutoff_utc="2025-10-01T00:00:00Z",
            max_feature_availability_utc="2025-11-19T06:00:00Z",
            data_revised_after_decision=True,
        )
        self.assertEqual(rec.timing_classification, "REVISED_DATA_UNVERIFIED")
        self.assertFalse(rec.validated_for_profitability)

    def test_timing_contract_excludes_stale_quotes(self) -> None:
        rec = validate_decision_time(
            sport="NFL",
            game_id="2025_10_BUF_KC",
            model_version="ag_v4_2_fundamental",
            price_regime="CONSENSUS_DLAB_T60M",
            quote_source="dlab_v2",
            scheduled_start_utc="2025-11-16T18:00:00Z",
            quote_timestamp_utc="2025-11-15T12:00:00Z",  # 29h old at T-60m (> 180m limit!)
            train_label_cutoff_utc="2025-11-12T05:00:00Z",
            max_feature_availability_utc="2025-11-12T05:00:00Z",
        )
        self.assertEqual(rec.timing_classification, "STALE_QUOTE_EXCLUDED")
        self.assertFalse(rec.validated_for_profitability)

    def test_timing_contract_rejects_same_day_ordering_violation(self) -> None:
        rec = validate_decision_time(
            sport="NCAAB",
            game_id="401799999",
            model_version="naive_same_day",
            price_regime="CONSENSUS_DLAB_T60M",
            quote_source="dlab_v2",
            scheduled_start_utc="2025-11-20T23:00:00Z",
            quote_timestamp_utc="2025-11-20T21:50:00Z",
            train_label_cutoff_utc="2025-11-19T06:00:00Z",
            max_feature_availability_utc="2025-11-20T20:00:00Z",
            same_day_feature_unverified=True,
        )
        self.assertEqual(rec.timing_classification, "SAME_DAY_ORDERING_VIOLATION")
        self.assertFalse(rec.validated_for_profitability)

    def test_timing_contract_rejects_closing_input_contamination(self) -> None:
        rec = validate_decision_time(
            sport="NBA",
            game_id="401700003",
            model_version="leaky_close_residual",
            price_regime="CONSENSUS_DLAB_T24H",
            quote_source="dlab_v2",
            scheduled_start_utc="2025-11-20T00:00:00Z",
            quote_timestamp_utc="2025-11-18T23:00:00Z",
            train_label_cutoff_utc="2025-11-17T06:00:00Z",
            max_feature_availability_utc="2025-11-18T06:00:00Z",
            uses_closing_odds_input=True,
        )
        self.assertEqual(rec.timing_classification, "CLOSING_INPUT_CONTAMINATION_REJECTED")
        self.assertFalse(rec.validated_for_profitability)


class TestReplayTimingEvidence(unittest.TestCase):
    """Cases that appeared verified in DEC-026 despite invalid or missing evidence."""

    def setUp(self) -> None:
        self.row = dict(
            sport="NFL", game_id="synthetic", model_version="test",
            price_regime="CONSENSUS_DLAB_T24H", quote_source="synthetic",
            scheduled_start_utc="2025-10-12T17:00:00Z",
            quote_timestamp_utc="2025-10-11T16:59:00Z",
            observation_timestamp_utc="2025-10-11T16:59:05Z",
            train_label_cutoff_utc="2025-10-09T17:00:00Z",
            calibration_cutoff_utc="2025-10-10T18:00:00Z",
            max_feature_availability_utc="2025-10-10T17:00:00Z",
        )

    def test_missing_or_malformed_evidence_never_verified(self) -> None:
        for field in (
            "scheduled_start_utc", "quote_timestamp_utc", "observation_timestamp_utc",
            "train_label_cutoff_utc", "calibration_cutoff_utc", "max_feature_availability_utc",
        ):
            for value in (None, "NaT", "bad", "2025-10-10", "2025-10-11T16:59:00"):
                with self.subTest(field=field, value=value):
                    rec = validate_decision_time(**{**self.row, field: value})
                    self.assertFalse(rec.validated_for_profitability)
                    self.assertIsNone(getattr(rec, field))

    def test_observation_and_quote_ordering_at_subsecond_precision(self) -> None:
        for kwargs, expected in (
            ({"observation_timestamp_utc": "2025-10-11T17:00:00.000001Z"}, "LATE_OBSERVATION_REJECTED"),
            ({"observation_timestamp_utc": "2025-10-11T16:58:59Z"}, "INVALID_OBSERVATION_REJECTED"),
            ({"quote_timestamp_utc": "2025-10-11T17:00:00.001Z"}, "POST_DECISION_QUOTE_REJECTED"),
            ({"quote_timestamp_utc": "2025-10-10T16:59:59.999999Z"}, "STALE_QUOTE_EXCLUDED"),
            ({"calibration_cutoff_utc": "2025-10-11T17:00:00Z"}, "LATER_TRAINED_WEIGHTS_REJECTED"),
            ({"decision_timestamp_override_utc": "2025-10-11T17:02:00Z"}, "INVALID_DECISION_REJECTED"),
            ({"decision_timestamp_override_utc": "not-a-timestamp"}, "INVALID_DECISION_REJECTED"),
            ({"max_quote_age_minutes": float("nan")}, "INVALID_STALENESS_LIMIT_REJECTED"),
            ({"price_regime": "TYPO_T24H"}, "UNKNOWN_HORIZON_REJECTED"),
        ):
            with self.subTest(kwargs=kwargs):
                rec = validate_decision_time(**{**self.row, **kwargs})
                self.assertFalse(rec.validated_for_profitability)
                self.assertEqual(rec.timing_classification, expected)
        rec = validate_decision_time(**{**self.row, "observation_timestamp_utc": "2025-10-11T13:00:00-04:00"})
        self.assertTrue(rec.validated_for_profitability)
        self.assertEqual(rec.observation_timestamp_utc, "2025-10-11T17:00:00Z")

    def test_snapshot_cannot_use_later_features_or_kickoff_as_quote(self) -> None:
        for regime in ("SPORTSBOOK_CLOSE_SIM", "CONSENSUS_DLAB_PREGAME", "SPORTSBOOK_OPEN_SIM"):
            with self.subTest(regime=regime):
                quote = "2025-10-12T16:55:00Z"
                row = {**self.row, "price_regime": regime, "quote_timestamp_utc": quote,
                       "observation_timestamp_utc": quote}
                valid = validate_decision_time(**row)
                self.assertTrue(valid.validated_for_profitability)
                self.assertEqual(valid.decision_timestamp_utc, quote)
                later = validate_decision_time(**{**row, "max_feature_availability_utc": "2025-10-12T16:56:00Z"})
                self.assertEqual(later.timing_classification, "FEATURE_AFTER_DECISION_REJECTED")
                for ts in ("2025-10-12T17:00:00Z", "2025-10-12T17:01:00Z"):
                    rec = validate_decision_time(**{**row, "quote_timestamp_utc": ts, "observation_timestamp_utc": ts})
                    self.assertEqual(rec.timing_classification, "POST_START_QUOTE_REJECTED")
                    self.assertFalse(rec.validated_for_profitability)
                if regime != "SPORTSBOOK_OPEN_SIM":
                    stale = validate_decision_time(**{**self.row, "price_regime": regime,
                                                     "observation_timestamp_utc": self.row["quote_timestamp_utc"]})
                    self.assertEqual(stale.timing_classification, "STALE_QUOTE_EXCLUDED")

    def test_undated_close_is_descriptive_only(self) -> None:
        rec = validate_decision_time(**{**self.row, "price_regime": "SPORTSBOOK_CLOSE_SIM",
                                      "quote_timestamp_utc": None, "observation_timestamp_utc": None})
        self.assertEqual(rec.timing_classification, "UNVERIFIED_CLOSE_TIMING")
        self.assertFalse(rec.validated_for_profitability)
        self.assertIsNone(rec.decision_timestamp_utc)

    def test_market_input_needs_its_own_timestamp_even_near_start(self) -> None:
        row = {**self.row, "price_regime": "CONSENSUS_DLAB_T5M", "quote_timestamp_utc": "2025-10-12T16:54:00Z",
               "observation_timestamp_utc": "2025-10-12T16:54:10Z", "uses_opening_odds_input": True}
        self.assertEqual(validate_decision_time(**row).timing_classification, "UNVERIFIED_FEATURE_TIMING")
        late = validate_decision_time(**row, opening_input_timestamp_utc="2025-10-12T16:56:00Z")
        self.assertEqual(late.timing_classification, "FEATURE_AFTER_DECISION_REJECTED")
        early = validate_decision_time(**row, opening_input_timestamp_utc="2025-10-11T16:00:00Z")
        self.assertTrue(early.validated_for_profitability)


if __name__ == "__main__":
    unittest.main()
