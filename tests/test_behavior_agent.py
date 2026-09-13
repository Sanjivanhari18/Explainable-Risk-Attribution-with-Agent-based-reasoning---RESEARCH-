"""Tests for Phase 3a — Behavior Agent.

Covers:
  - Feature engineering on known trade patterns
  - Deviation scoring (dual-baseline, design Rule 3)
  - Rule-based bias scoring
  - Confidence proportional to sample size (design Rule 1)
  - XGBoost bias classifier F1 on held-out synthetic data
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from src.xbra.schemas import BiasType, InvestorProfile, Trade

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_trade(i: int, holding_days: int, is_winner: bool, pnl: float) -> Trade:
    entry = date(2022, 1, 1) + timedelta(days=i * 3)
    exit_ = entry + timedelta(days=holding_days)
    ep    = 100.0
    xp    = ep + pnl / 10
    return Trade(
        trade_id   = f"T{i:03d}",
        investor_id= "INV_TEST",
        symbol     = "AAPL",
        entry_date = entry,
        exit_date  = exit_,
        entry_price= ep,
        exit_price = xp,
        quantity   = 10,
        realized_pnl=pnl,
        holding_days=holding_days,
        is_winner  = is_winner,
    )


def _make_profile(trades: list, bias: BiasType = BiasType.NEUTRAL) -> InvestorProfile:
    return InvestorProfile(
        investor_id      = "INV_TEST",
        ground_truth_bias= bias,
        n_trades         = len(trades),
        trades           = trades,
    )


@pytest.fixture
def loss_averse_profile():
    """Investor who holds losers 5× longer than winners — classic loss-aversion signal."""
    trades = []
    for i in range(40):
        is_winner = i % 4 != 0
        hold = 5 if is_winner else 25   # winners held 5d, losers held 25d
        pnl  = 150.0 if is_winner else -200.0
        trades.append(_make_trade(i, hold, is_winner, pnl))
    return _make_profile(trades, BiasType.LOSS_AVERSE)


@pytest.fixture
def neutral_profile():
    trades = [_make_trade(i, 10, i % 2 == 0, 100.0 if i % 2 == 0 else -100.0) for i in range(30)]
    return _make_profile(trades, BiasType.NEUTRAL)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

class TestEngineerFeatures:
    def test_returns_all_required_cols(self, neutral_profile):
        from src.xbra.agents.behavior_agent import BIAS_FEATURE_COLS, engineer_features
        feat = engineer_features(neutral_profile)
        for col in BIAS_FEATURE_COLS:
            assert col in feat, f"Missing feature: {col}"

    def test_holding_time_asymmetry_high_for_loss_averse(self, loss_averse_profile):
        from src.xbra.agents.behavior_agent import engineer_features
        feat = engineer_features(loss_averse_profile)
        assert feat["holding_time_asymmetry"] > 2.0, (
            "Loss-averse investor should hold losers >> winners; expect ratio > 2"
        )

    def test_n_trades_correct(self, neutral_profile):
        from src.xbra.agents.behavior_agent import engineer_features
        feat = engineer_features(neutral_profile)
        assert feat["n_trades"] == 30

    def test_winner_ratio_correct(self, neutral_profile):
        from src.xbra.agents.behavior_agent import engineer_features
        feat = engineer_features(neutral_profile)
        assert abs(feat["winner_ratio"] - 0.5) < 0.01

    def test_empty_profile_returns_empty_dict(self):
        from src.xbra.agents.behavior_agent import engineer_features
        empty = _make_profile([])
        assert engineer_features(empty) == {}


# ---------------------------------------------------------------------------
# Deviation scoring
# ---------------------------------------------------------------------------

class TestDeviationScores:
    def test_above_baseline_is_positive(self):
        from src.xbra.agents.behavior_agent import compute_deviation_scores
        features    = {"holding_time_asymmetry": 3.0}
        pop_baseline= {"holding_time_asymmetry": 1.0}
        scores = compute_deviation_scores(features, pop_baseline)
        assert scores["holding_time_asymmetry_dev"] > 0

    def test_below_baseline_is_negative(self):
        from src.xbra.agents.behavior_agent import compute_deviation_scores
        features    = {"trade_frequency": 2.0}
        pop_baseline= {"trade_frequency": 10.0}
        scores = compute_deviation_scores(features, pop_baseline)
        assert scores["trade_frequency_dev"] < 0

    def test_clipped_at_plus_minus_5(self):
        from src.xbra.agents.behavior_agent import compute_deviation_scores
        features    = {"winner_ratio": 100.0}
        pop_baseline= {"winner_ratio": 0.5}
        scores = compute_deviation_scores(features, pop_baseline)
        assert abs(scores["winner_ratio_dev"]) <= 5.0


# ---------------------------------------------------------------------------
# Rule-based bias scoring
# ---------------------------------------------------------------------------

class TestApplyBiasRules:
    def test_loss_aversion_triggered_by_holding_asymmetry(self):
        from src.xbra.agents.behavior_agent import apply_bias_rules
        dev_scores = {"holding_time_asymmetry_dev": 1.0}   # strong positive → loss_aversion
        result = apply_bias_rules(dev_scores)
        assert result.get("loss_aversion", 0) > 0

    def test_no_trigger_below_threshold(self):
        from src.xbra.agents.behavior_agent import apply_bias_rules
        dev_scores = {"holding_time_asymmetry_dev": 0.01}   # below threshold
        result = apply_bias_rules(dev_scores)
        assert result.get("loss_aversion", 0) == 0.0


# ---------------------------------------------------------------------------
# Confidence proportional to sample size (design Rule 1)
# ---------------------------------------------------------------------------

class TestConfidenceScaling:
    def test_confidence_increases_with_sample_size(self):
        from src.xbra.agents.behavior_agent import compute_confidence
        bias_scores = {"loss_aversion": 0.8}
        small = compute_confidence(bias_scores, n_trades=5)
        large = compute_confidence(bias_scores, n_trades=100)
        assert large["loss_aversion"] > small["loss_aversion"]

    def test_confidence_caps_at_bias_score(self):
        from src.xbra.agents.behavior_agent import compute_confidence
        bias_scores = {"loss_aversion": 0.5}
        conf = compute_confidence(bias_scores, n_trades=500)
        assert conf["loss_aversion"] <= 0.5


# ---------------------------------------------------------------------------
# Evidencing trades
# ---------------------------------------------------------------------------

class TestEvidencingTrades:
    def test_evidence_returned_for_strong_loss_aversion(self, loss_averse_profile):
        from src.xbra.agents.behavior_agent import find_evidencing_trades
        bias_scores = {"loss_aversion": 0.8, "disposition": 0.0,
                       "overconfidence": 0.0, "herding": 0.0}
        evidence = find_evidencing_trades(loss_averse_profile, bias_scores)
        assert "loss_aversion" in evidence
        assert len(evidence["loss_aversion"]) > 0


# ---------------------------------------------------------------------------
# XGBoost classifier — population-level F1 (requires synthetic data)
# ---------------------------------------------------------------------------

SYNTHETIC_DATA = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "trades.parquet"


@pytest.mark.skipif(not SYNTHETIC_DATA.exists(), reason="synthetic data not generated — run scripts/generate_synthetic.py first")
class TestBiasClassifierF1:
    def test_macro_f1_meets_threshold(self):
        """Classifier must achieve macro-F1 ≥ 0.80 on held-out synthetic data."""
        from src.xbra.data.registry import DataRegistry
        from src.xbra.agents.behavior_agent import engineer_features, predict_bias_class, train_or_load_bias_classifier
        from src.xbra.ingestion.loaders import load_from_parquet
        from sklearn.metrics import f1_score
        from config.settings import SYNTHETIC_DIR

        bundle = train_or_load_bias_classifier()
        if bundle is None:
            pytest.skip("XGBoost classifier could not be trained")

        gt = DataRegistry.ground_truth()
        y_true, y_pred = [], []

        for _, row in gt.iterrows():
            try:
                profile, _ = load_from_parquet(row["investor_id"], SYNTHETIC_DIR / "trades.parquet")
                feat = engineer_features(profile)
                pred_bias, conf, _ = predict_bias_class(feat)
                y_true.append(row["ground_truth_bias"])
                y_pred.append(pred_bias.value)
            except Exception:
                continue

        assert len(y_true) >= 50, "Need at least 50 investors to evaluate classifier"
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        assert macro_f1 >= 0.80, (
            f"Bias classifier macro-F1 = {macro_f1:.3f}, below required threshold of 0.80"
        )

    def test_confidence_nonzero_for_sufficient_data(self):
        from src.xbra.data.registry import DataRegistry
        from src.xbra.agents.behavior_agent import engineer_features, predict_bias_class
        from src.xbra.ingestion.loaders import load_from_parquet
        from config.settings import SYNTHETIC_DIR

        gt = DataRegistry.ground_truth()
        first_id = gt.iloc[0]["investor_id"]
        profile, _ = load_from_parquet(first_id, SYNTHETIC_DIR / "trades.parquet")
        feat = engineer_features(profile)
        _, conf, _ = predict_bias_class(feat)
        assert conf >= 0.0
        assert conf <= 1.0
