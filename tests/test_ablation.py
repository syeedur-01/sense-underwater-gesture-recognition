"""Unit tests for src/evaluation/ablation.py (Phase 10 / E17)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.ablation import (
    NUM_CLASSES,
    build_per_class_gap_table,
    compute_per_scenario_metrics,
    paired_scenario_test,
    widening_gap_correlation,
)
from src.evaluation.metrics import evaluate_predictions


class TestPerScenarioMetrics:
    def test_pooled_confusion_matches_scenarios(self):
        split_df = pd.DataFrame(
            {
                "scenario": ["biograd-A"] * 4 + ["genova-A"] * 4,
            }
        )
        y_true = [0, 0, 1, 2, 0, 1, 2, 2]
        y_pred = [0, 1, 1, 2, 0, 1, 2, 0]

        full_cm = np.asarray(
            evaluate_predictions(y_true, y_pred, num_classes=NUM_CLASSES)["confusion_matrix"]
        )
        scen_df = compute_per_scenario_metrics(split_df, y_true, y_pred, expected_confusion=full_cm)

        assert list(scen_df["scenario"]) == ["biograd-A", "genova-A"]
        assert scen_df["n_test_pairs"].sum() == len(y_true)
        assert scen_df.loc[0, "accuracy"] == pytest.approx(0.75)
        assert scen_df.loc[1, "accuracy"] == pytest.approx(0.75)
        assert scen_df.loc[0, "classes_present"] == 3
        assert scen_df.loc[0, "coverage"] == pytest.approx(3 / 17)

    def test_mismatched_confusion_raises(self):
        split_df = pd.DataFrame({"scenario": ["s1", "s2"]})
        wrong_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
        with pytest.raises(ValueError, match="do not match"):
            compute_per_scenario_metrics(split_df, [0, 1], [0, 1], expected_confusion=wrong_cm)


class TestStatisticalTests:
    def test_paired_scenario_test_detects_clear_difference(self):
        b = [0.70, 0.72, 0.74, 0.76, 0.78, 0.80, 0.82, 0.84]
        a = [v + 0.05 + (i % 3) * 0.002 for i, v in enumerate(b)]
        res = paired_scenario_test(a, b)
        assert res["n"] == 8
        assert res["mean_diff"] > 0.049
        assert res["significant"] is True
        assert res["selected_test"] in ("paired_t", "wilcoxon")

    def test_paired_scenario_test_all_zero_diff(self):
        b = [0.80, 0.85, 0.90, 0.92]
        res = paired_scenario_test(b, b)
        assert res["mean_diff"] == 0.0
        assert res["significant"] is False
        assert res["t_p"] == 1.0

    def test_widening_gap_correlation_monotonic(self):
        base = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
        # Gap shrinks as base accuracy rises (widens when difficulty = 1 - base rises)
        full = [0.65, 0.70, 0.76, 0.83, 0.91, 0.95]
        res = widening_gap_correlation(base, full)
        assert res["spearman_rho"] == pytest.approx(1.0)
        assert res["spearman_p"] < 0.01


class TestPerClassGap:
    def test_gap_sorting_and_depth_flag(self):
        pc_full = pd.DataFrame(
            {
                "class_id": [0, 12],
                "class_name": ["start_comm", "two"],
                "support": [100, 50],
                "accuracy": [0.95, 0.96],
                "precision": [0.95, 0.96],
                "recall": [0.95, 0.96],
                "f1": [0.95, 0.96],
            }
        )
        pc_mono = pd.DataFrame(
            {
                "class_id": [0, 12],
                "class_name": ["start_comm", "two"],
                "support": [100, 50],
                "accuracy": [0.96, 0.88],
                "precision": [0.96, 0.88],
                "recall": [0.96, 0.88],
                "f1": [0.96, 0.88],
            }
        )
        gap = build_per_class_gap_table(pc_full, pc_mono)
        assert gap.loc[0, "class_name"] == "two"
        assert bool(gap.loc[0, "depth_candidate"]) is True
        assert gap.loc[0, "f1_diff"] == pytest.approx(0.08)
        assert gap.loc[1, "f1_diff"] == pytest.approx(-0.01)
