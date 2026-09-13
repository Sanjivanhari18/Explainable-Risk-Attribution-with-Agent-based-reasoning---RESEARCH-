"""Tests for Phase 4 — Explainability (verifier + narrative).

Covers:
  - Number extraction from text
  - Numeric consistency check (design Rule 2)
  - fix_numbers_in_text
  - Rule-based explanation generation (LLM-free path)
  - explainability_node schema validation
"""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Verifier — extract_numbers_from_text
# ---------------------------------------------------------------------------

class TestExtractNumbers:
    def test_extracts_integers(self):
        from src.xbra.explainability.verifier import extract_numbers_from_text
        assert 42 in extract_numbers_from_text("You held 42 trades.")

    def test_extracts_floats(self):
        from src.xbra.explainability.verifier import extract_numbers_from_text
        nums = extract_numbers_from_text("ratio: 3.14 vs 2.71")
        assert any(abs(n - 3.14) < 0.01 for n in nums)

    def test_empty_string_returns_empty(self):
        from src.xbra.explainability.verifier import extract_numbers_from_text
        assert extract_numbers_from_text("") == []

    def test_no_numbers_returns_empty(self):
        from src.xbra.explainability.verifier import extract_numbers_from_text
        assert extract_numbers_from_text("no numbers here at all") == []


# ---------------------------------------------------------------------------
# Verifier — verify_explanation
# ---------------------------------------------------------------------------

class TestVerifyExplanation:
    def test_passes_when_all_values_present(self):
        from src.xbra.explainability.verifier import verify_explanation
        explanation = {"pattern": "ratio 2.50 vs 1.00, risk 30%"}
        expected    = {"metric": 2.5, "population": 1.0, "risk_pct": 30.0}
        assert verify_explanation(explanation, expected) is True

    def test_fails_when_value_missing(self):
        from src.xbra.explainability.verifier import verify_explanation
        explanation = {"pattern": "no numbers in here at all"}
        expected    = {"metric": 5.0}
        assert verify_explanation(explanation, expected) is False

    def test_zero_expected_always_passes(self):
        from src.xbra.explainability.verifier import verify_explanation
        explanation = {"pattern": "no numbers"}
        expected    = {"metric": 0.0}
        assert verify_explanation(explanation, expected) is True

    def test_within_tolerance_passes(self):
        from src.xbra.explainability.verifier import verify_explanation, TOLERANCE
        expected_val = 10.0
        close_val = expected_val * (1 + TOLERANCE * 0.9)   # just inside tolerance
        explanation = {"pattern": f"value {close_val:.2f}"}
        assert verify_explanation(explanation, {"metric": expected_val}) is True

    def test_outside_tolerance_fails(self):
        from src.xbra.explainability.verifier import verify_explanation, TOLERANCE
        expected_val = 10.0
        far_val = expected_val * (1 + TOLERANCE * 2.0)   # outside tolerance
        explanation = {"pattern": f"value {far_val:.2f}"}
        assert verify_explanation(explanation, {"metric": expected_val}) is False


# ---------------------------------------------------------------------------
# fix_numbers_in_text (best-effort correction)
# ---------------------------------------------------------------------------

class TestFixNumbers:
    def test_smoke_no_crash(self):
        from src.xbra.explainability.verifier import fix_numbers_in_text
        result = fix_numbers_in_text("The ratio is 99.0", {"correct": 3.14})
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Rule-based explanation (LLM-free fallback)
# ---------------------------------------------------------------------------

class TestRuleBasedExplanation:
    def _trades(self):
        return [
            {"trade_id": f"T{i}", "symbol": "AAPL",
             "entry_date": f"2022-01-{i+1:02d}", "exit_date": f"2022-02-{i+1:02d}",
             "holding_days": 30, "realized_pnl": -100.0 if i % 2 else 100.0}
            for i in range(5)
        ]

    def test_loss_aversion_explanation_contains_metric(self):
        from src.xbra.explainability.narrative import _rule_based_explanation
        parts = _rule_based_explanation(
            "loss_aversion",
            metric_value=3.5,
            population_median=1.0,
            evidence_trades=["T0", "T1"],
            risk_pct=40.0,
            trades=self._trades(),
        )
        assert "pattern" in parts
        assert "evidence" in parts
        assert "consequence" in parts
        # Metric value must appear in the pattern (design Rule 2)
        assert "3.5" in parts["pattern"] or "3" in parts["pattern"]

    def test_unknown_bias_fallback(self):
        from src.xbra.explainability.narrative import _rule_based_explanation
        parts = _rule_based_explanation(
            "unknown_bias",
            metric_value=1.0,
            population_median=0.5,
            evidence_trades=[],
            risk_pct=10.0,
            trades=[],
        )
        assert isinstance(parts, dict)


# ---------------------------------------------------------------------------
# explainability_node schema
# ---------------------------------------------------------------------------

class TestExplainabilityNode:
    def _minimal_state(self):
        from src.xbra.schemas import (
            BehaviorAgentOutput, ExplanationOutput, FusedBiasVector,
            InvestorProfile, RiskAgentOutput, StrategyAgentOutput,
            StrategyArchetype, BiasType,
        )
        from datetime import date, timedelta
        from src.xbra.schemas import Trade

        trades = [
            Trade(trade_id=f"T{i}", investor_id="X", symbol="AAPL",
                  entry_date=date(2022,1,1)+timedelta(days=i*5),
                  exit_date=date(2022,1,1)+timedelta(days=i*5+3),
                  entry_price=100.0, exit_price=105.0, quantity=10,
                  realized_pnl=50.0, holding_days=3, is_winner=True)
            for i in range(30)
        ]
        profile = InvestorProfile(
            investor_id="X", ground_truth_bias=BiasType.NEUTRAL,
            n_trades=30, trades=trades,
        )
        behavior = BehaviorAgentOutput(
            investor_id="X",
            loss_aversion_score=0.1,
            overconfidence_score=0.05,
            herding_score=0.05,
            disposition_score=0.05,
            features={"holding_time_asymmetry": 1.0, "trade_frequency": 5.0,
                      "early_exit_winner_rate": 0.3, "momentum_follow_rate": 0.5},
        )
        risk = RiskAgentOutput(
            investor_id="X",
            max_drawdown=-0.05, sharpe_ratio=1.2, sortino_ratio=1.5,
            var_95=-0.01, concentration=0.3,
            r_behavioral_pct=30.0, r_market_pct=40.0, r_interaction_pct=30.0,
            peer_percentile=60.0,
        )
        fused = FusedBiasVector(
            investor_id="X",
            loss_aversion=0.3, overconfidence=0.1, herding=0.1, disposition=0.1,
            dominant_bias=BiasType.LOSS_AVERSE, silhouette_score=0.4,
            predicted_bias=BiasType.LOSS_AVERSE,
        )
        return {
            "investor_profile": profile.model_dump(),
            "behavior_output":  behavior.model_dump(),
            "risk_output":      risk.model_dump(),
            "fused_bias":       fused.model_dump(),
            "errors": [], "stage": "test",
        }

    def test_output_has_explanation_key(self):
        from src.xbra.explainability.narrative import explainability_node
        state  = self._minimal_state()
        result = explainability_node(state)
        assert "explanation" in result

    def test_output_is_valid_schema(self):
        from src.xbra.explainability.narrative import explainability_node
        from src.xbra.schemas import ExplanationOutput
        state  = self._minimal_state()
        result = explainability_node(state)
        expl   = ExplanationOutput(**result["explanation"])
        assert expl.investor_id == "X"

    def test_missing_inputs_returns_error(self):
        from src.xbra.explainability.narrative import explainability_node
        result = explainability_node({"errors": [], "stage": "test"})
        assert result.get("errors")
