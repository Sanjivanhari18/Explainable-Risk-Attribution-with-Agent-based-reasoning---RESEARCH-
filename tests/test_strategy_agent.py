"""Tests for Phase 3b — Strategy Agent.

Covers:
  - Feature extraction on known trade patterns
  - Archetype assignment stability (same seed → same cluster)
  - Oscillation detection logic
  - Strategy-adjusted bias severity
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from src.xbra.schemas import StrategyArchetype


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_trades(n: int, freq_days: int = 3, holding_days: int = 10, symbol: str = "AAPL") -> list[dict]:
    trades = []
    for i in range(n):
        entry = date(2022, 1, 1) + timedelta(days=i * freq_days)
        exit_ = entry + timedelta(days=holding_days)
        trades.append({
            "trade_id":    f"T{i:03d}",
            "investor_id": "INV_TEST",
            "symbol":      symbol,
            "entry_date":  entry.isoformat(),
            "exit_date":   exit_.isoformat(),
            "entry_price": 100.0,
            "exit_price":  105.0,
            "quantity":    10,
            "realized_pnl": 50.0,
            "holding_days": holding_days,
            "is_winner":   True,
        })
    return trades


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

class TestExtractStrategyFeatures:
    def test_required_keys_present(self):
        from src.xbra.agents.strategy_agent import extract_strategy_features
        trades = _make_trades(30)
        feat = extract_strategy_features(trades)
        required = ["trade_frequency", "sector_herfindahl", "median_holding_days",
                    "turnover_rate", "n_unique_symbols"]
        for k in required:
            assert k in feat, f"Missing key: {k}"

    def test_single_symbol_gives_max_herfindahl(self):
        from src.xbra.agents.strategy_agent import extract_strategy_features
        trades = _make_trades(20, symbol="AAPL")
        feat = extract_strategy_features(trades)
        assert abs(feat["sector_herfindahl"] - 1.0) < 0.01

    def test_empty_trades_returns_empty(self):
        from src.xbra.agents.strategy_agent import extract_strategy_features
        assert extract_strategy_features([]) == {}

    def test_high_frequency_detected(self):
        from src.xbra.agents.strategy_agent import extract_strategy_features
        # 1 trade per day → very high frequency
        trades = _make_trades(60, freq_days=1, holding_days=1)
        feat = extract_strategy_features(trades)
        assert feat["trade_frequency"] > 10.0


# ---------------------------------------------------------------------------
# Archetype assignment
# ---------------------------------------------------------------------------

class TestAssignArchetype:
    def test_returns_valid_archetype(self):
        from src.xbra.agents.strategy_agent import assign_archetype
        feat = {"trade_frequency": 5.0, "sector_herfindahl": 0.3,
                "median_holding_days": 15.0, "std_holding_days": 5.0,
                "p25_holding_days": 10.0, "p75_holding_days": 20.0,
                "turnover_rate": 0.5, "n_unique_symbols": 4.0}
        arch = assign_archetype(feat)
        assert isinstance(arch, StrategyArchetype)

    def test_same_seed_gives_same_result(self):
        """Cluster assignment must be deterministic (design Rule 9)."""
        from src.xbra.agents.strategy_agent import assign_archetype
        feat = {"trade_frequency": 25.0, "sector_herfindahl": 0.9,
                "median_holding_days": 1.0, "std_holding_days": 0.5,
                "p25_holding_days": 1.0, "p75_holding_days": 1.0,
                "turnover_rate": 2.0, "n_unique_symbols": 2.0}
        results = {assign_archetype(feat) for _ in range(5)}
        assert len(results) == 1, "Archetype assignment must be deterministic"

    def test_high_frequency_returns_valid_archetype(self):
        """Very high frequency features always produce a valid StrategyArchetype."""
        from src.xbra.agents.strategy_agent import assign_archetype
        feat = {"trade_frequency": 40.0, "sector_herfindahl": 0.9,
                "median_holding_days": 1.0, "std_holding_days": 0.5,
                "p25_holding_days": 1.0, "p75_holding_days": 1.0,
                "turnover_rate": 5.0, "n_unique_symbols": 1.0}
        arch = assign_archetype(feat)
        assert isinstance(arch, StrategyArchetype)


# ---------------------------------------------------------------------------
# Oscillation detection
# ---------------------------------------------------------------------------

class TestOscillation:
    def test_short_history_no_oscillation(self):
        from src.xbra.agents.strategy_agent import detect_archetype_oscillation
        trades = _make_trades(10)   # only 30 days of history
        assert detect_archetype_oscillation(trades) is False

    def test_empty_trades_no_oscillation(self):
        from src.xbra.agents.strategy_agent import detect_archetype_oscillation
        assert detect_archetype_oscillation([]) is False


# ---------------------------------------------------------------------------
# Bias adjustment
# ---------------------------------------------------------------------------

class TestAdjustBias:
    def test_overconfidence_reduced_for_day_trader(self):
        from src.xbra.agents.strategy_agent import adjust_bias_for_strategy
        bias_scores = {"overconfidence": 0.8, "loss_aversion": 0.3}
        # day trader's expected frequency covers high trading — overconfidence should be dampened
        adj = adjust_bias_for_strategy(
            bias_scores,
            StrategyArchetype.DAY_TRADER,
            {"trade_frequency": 25.0},
        )
        assert adj["overconfidence"] <= bias_scores["overconfidence"]

    def test_other_biases_unchanged(self):
        from src.xbra.agents.strategy_agent import adjust_bias_for_strategy
        bias_scores = {"loss_aversion": 0.6}
        adj = adjust_bias_for_strategy(
            bias_scores,
            StrategyArchetype.SWING_TRADER,
            {"trade_frequency": 8.0},
        )
        assert adj["loss_aversion"] == pytest.approx(bias_scores["loss_aversion"])
