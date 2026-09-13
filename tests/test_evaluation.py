"""Tests for Phase 7 — Evaluation modules.

Covers:
  - compute_classification_metrics on known labels
  - summarize_stability groupby logic
  - consistency_check_stats from SQLite logger
  - ablation monolithic baseline smoke (requires synthetic data)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Bias classification metrics
# ---------------------------------------------------------------------------

class TestClassificationMetrics:
    def test_perfect_predictions(self):
        from src.xbra.evaluation.metrics import compute_classification_metrics
        labels = ["loss_averse", "overconfident", "herding", "disposition", "neutral", "mixed"]
        df = compute_classification_metrics(labels, labels)
        macro = df[df["class"] == "macro avg"].iloc[0]
        assert macro["f1"] == pytest.approx(1.0, abs=0.001)

    def test_all_wrong_low_f1(self):
        from src.xbra.evaluation.metrics import compute_classification_metrics
        y_true = ["loss_averse"] * 5 + ["overconfident"] * 5
        y_pred = ["overconfident"] * 5 + ["loss_averse"] * 5
        df = compute_classification_metrics(y_true, y_pred)
        macro = df[df["class"] == "macro avg"].iloc[0]
        assert macro["f1"] < 0.1

    def test_output_has_required_columns(self):
        from src.xbra.evaluation.metrics import compute_classification_metrics
        df = compute_classification_metrics(["loss_averse"], ["loss_averse"])
        for col in ["class", "precision", "recall", "f1", "support"]:
            assert col in df.columns


# ---------------------------------------------------------------------------
# SHAP stability summary
# ---------------------------------------------------------------------------

class TestSummarizeStability:
    def test_groups_by_bias(self):
        from src.xbra.evaluation.shap_stability import summarize_stability
        detail = pd.DataFrame([
            {"investor_id": "A", "bias": "loss_aversion", "top3_fraction": 0.9, "stable": True},
            {"investor_id": "B", "bias": "loss_aversion", "top3_fraction": 0.7, "stable": False},
            {"investor_id": "A", "bias": "herding",       "top3_fraction": 0.5, "stable": False},
        ])
        summary = summarize_stability(detail)
        assert set(summary["bias"]) == {"loss_aversion", "herding"}

    def test_mean_fraction_correct(self):
        from src.xbra.evaluation.shap_stability import summarize_stability
        detail = pd.DataFrame([
            {"investor_id": "A", "bias": "herding", "top3_fraction": 0.8, "stable": True},
            {"investor_id": "B", "bias": "herding", "top3_fraction": 0.6, "stable": False},
        ])
        summary = summarize_stability(detail)
        row = summary[summary["bias"] == "herding"].iloc[0]
        assert abs(row["mean_top3_fraction"] - 0.7) < 0.01

    def test_empty_df_returns_empty(self):
        from src.xbra.evaluation.shap_stability import summarize_stability
        result = summarize_stability(pd.DataFrame())
        assert result.empty


# ---------------------------------------------------------------------------
# SQLite logger stats
# ---------------------------------------------------------------------------

class TestSQLiteLogger:
    def test_log_call_no_crash(self):
        from src.xbra.utils.sqlite_logger import log_call
        log_call("test_module", investor_id="X", stage="test", duration_ms=12.5, success=True)

    def test_log_consistency_check_no_crash(self):
        from src.xbra.utils.sqlite_logger import log_consistency_check
        log_consistency_check(
            investor_id="X", bias_name="test_bias", passed=True,
            expected={"metric": 3.5}, full_text="3.5 vs 1.0",
        )

    def test_consistency_stats_returns_dict(self):
        from src.xbra.utils.sqlite_logger import consistency_check_stats
        stats = consistency_check_stats()
        assert "total" in stats and "passed" in stats and "failed" in stats

    def test_latency_stats_returns_dict(self):
        from src.xbra.utils.sqlite_logger import latency_stats
        stats = latency_stats()
        assert isinstance(stats, dict)


# ---------------------------------------------------------------------------
# Ablation — monolithic baseline (requires synthetic data)
# ---------------------------------------------------------------------------

SYNTHETIC_DATA = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "trades.parquet"


@pytest.mark.skipif(
    not SYNTHETIC_DATA.exists(),
    reason="synthetic data not generated — run scripts/generate_synthetic.py first"
)
class TestMonolithicBaseline:
    def test_returns_macro_f1(self):
        from src.xbra.data.registry import DataRegistry
        from src.xbra.evaluation.ablation import monolithic_xgb_baseline
        ids = DataRegistry.investor_ids()[:20]   # small subset for speed
        result = monolithic_xgb_baseline(ids)
        assert "macro_f1" in result
        assert 0.0 <= result["macro_f1"] <= 1.0

    def test_y_true_y_pred_same_length(self):
        from src.xbra.data.registry import DataRegistry
        from src.xbra.evaluation.ablation import monolithic_xgb_baseline
        ids = DataRegistry.investor_ids()[:20]
        result = monolithic_xgb_baseline(ids)
        assert len(result["y_true"]) == len(result["y_pred"])
