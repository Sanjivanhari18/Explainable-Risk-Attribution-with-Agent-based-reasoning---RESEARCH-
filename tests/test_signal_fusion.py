"""Tests for Phase 3c — Signal Fusion Layer.

Covers:
  - Score normalisation
  - Weighted combination correctness
  - Dominant bias selection
  - Silhouette validation (smoke test)
  - fusion_node output schema validation
"""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_behavior(inv_id: str, la=0.0, oc=0.0, h=0.0, d=0.0, features=None):
    from src.xbra.schemas import BehaviorAgentOutput
    return BehaviorAgentOutput(
        investor_id          = inv_id,
        loss_aversion_score  = la,
        overconfidence_score = oc,
        herding_score        = h,
        disposition_score    = d,
        features             = features or {},
    )


def _make_market(inv_id: str, explains_flags=None):
    from src.xbra.schemas import MarketAgentOutput
    return MarketAgentOutput(
        investor_id          = inv_id,
        market_explains_flags= explains_flags or {},
        confidence           = 1.0,
    )


def _make_strategy(inv_id: str, adj_biases=None):
    from src.xbra.schemas import StrategyAgentOutput, StrategyArchetype
    return StrategyAgentOutput(
        investor_id              = inv_id,
        archetype                = StrategyArchetype.SWING_TRADER,
        consistency_flag         = True,
        turnover_rate            = 0.1,
        sector_herfindahl        = 0.3,
        archetype_oscillation    = False,
        strategy_adjusted_biases = adj_biases or {},
    )


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

class TestNormalizeScores:
    def test_max_becomes_one(self):
        from src.xbra.fusion.signal_fusion import normalize_scores
        scores = {"a": 0.2, "b": 0.5, "c": 0.1}
        norm = normalize_scores(scores)
        assert max(norm.values()) == pytest.approx(1.0)

    def test_proportions_preserved(self):
        from src.xbra.fusion.signal_fusion import normalize_scores
        scores = {"a": 0.4, "b": 0.2}
        norm = normalize_scores(scores)
        assert norm["a"] == pytest.approx(norm["b"] * 2, abs=0.001)

    def test_empty_dict_unchanged(self):
        from src.xbra.fusion.signal_fusion import normalize_scores
        assert normalize_scores({}) == {}


# ---------------------------------------------------------------------------
# Weighted combination
# ---------------------------------------------------------------------------

class TestWeightedCombine:
    def test_output_keys_are_four_biases(self):
        from src.xbra.fusion.signal_fusion import weighted_combine
        b = _make_behavior("X", la=0.8, oc=0.2, h=0.1, d=0.1)
        m = _make_market("X")
        s = _make_strategy("X")
        result = weighted_combine(b, m, s)
        assert set(result.keys()) == {"loss_aversion", "overconfidence", "herding", "disposition"}

    def test_dominant_bias_gets_highest_score(self):
        from src.xbra.fusion.signal_fusion import weighted_combine
        b = _make_behavior("X", la=0.9, oc=0.1, h=0.05, d=0.05)
        m = _make_market("X")
        s = _make_strategy("X")
        result = weighted_combine(b, m, s)
        assert result["loss_aversion"] == max(result.values())

    def test_market_dampens_when_market_explains(self):
        from src.xbra.fusion.signal_fusion import weighted_combine
        b = _make_behavior("X", la=0.8)
        # All trades explained by market → full dampening
        m = _make_market("X", explains_flags={f"T{i}": True for i in range(10)})
        s = _make_strategy("X")
        dampened = weighted_combine(b, m, s)

        m2 = _make_market("X", explains_flags={})
        undampened = weighted_combine(b, m2, s)

        assert dampened["loss_aversion"] < undampened["loss_aversion"]


# ---------------------------------------------------------------------------
# Dominant bias
# ---------------------------------------------------------------------------

class TestPickDominantBias:
    def test_clear_dominant_selected(self):
        from src.xbra.fusion.signal_fusion import pick_dominant_bias
        from src.xbra.schemas import BiasType
        scores = {"loss_aversion": 0.7, "overconfidence": 0.1, "herding": 0.05, "disposition": 0.05}
        assert pick_dominant_bias(scores) == BiasType.LOSS_AVERSE

    def test_all_low_returns_neutral(self):
        from src.xbra.fusion.signal_fusion import pick_dominant_bias
        from src.xbra.schemas import BiasType
        scores = {"loss_aversion": 0.01, "overconfidence": 0.02, "herding": 0.01, "disposition": 0.01}
        assert pick_dominant_bias(scores) == BiasType.NEUTRAL


# ---------------------------------------------------------------------------
# Silhouette validation
# ---------------------------------------------------------------------------

class TestSilhouetteValidation:
    def test_smoke(self):
        import pandas as pd
        from src.xbra.fusion.signal_fusion import validate_with_silhouette
        df = pd.DataFrame({
            "loss_aversion":  [0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.5, 0.5],
            "overconfidence": [0.1, 0.1, 0.8, 0.9, 0.1, 0.1, 0.5, 0.4],
            "herding":        [0.1, 0.1, 0.1, 0.1, 0.9, 0.8, 0.5, 0.4],
            "disposition":    [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.5, 0.6],
        })
        score = validate_with_silhouette(df)
        assert -1.0 <= score <= 1.0   # valid silhouette range

    def test_too_few_rows_returns_zero(self):
        import pandas as pd
        from src.xbra.fusion.signal_fusion import validate_with_silhouette
        df = pd.DataFrame({
            "loss_aversion": [0.5, 0.6], "overconfidence": [0.3, 0.3],
            "herding": [0.1, 0.1],       "disposition": [0.1, 0.0],
        })
        assert validate_with_silhouette(df) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# fusion_node schema
# ---------------------------------------------------------------------------

class TestFusionNode:
    def test_output_has_fused_bias_key(self):
        from src.xbra.fusion.signal_fusion import fusion_node
        from src.xbra.schemas import FusedBiasVector

        state = {
            "behavior_output": _make_behavior("X", la=0.8, oc=0.1, h=0.1, d=0.1).model_dump(),
            "market_output":   _make_market("X").model_dump(),
            "strategy_output": _make_strategy("X").model_dump(),
            "errors": [], "stage": "test",
        }
        result = fusion_node(state)
        assert "fused_bias" in result
        # Must be deserializable into the typed schema
        fused = FusedBiasVector(**result["fused_bias"])
        assert 0.0 <= fused.loss_aversion <= 1.0

    def test_missing_inputs_adds_error(self):
        from src.xbra.fusion.signal_fusion import fusion_node
        state = {"errors": [], "stage": "test"}
        result = fusion_node(state)
        assert result.get("errors")
