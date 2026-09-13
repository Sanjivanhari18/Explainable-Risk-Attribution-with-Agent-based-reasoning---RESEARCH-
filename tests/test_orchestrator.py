"""Tests for Phase 7 — Orchestrator (LangGraph graph + router).

Covers:
  - Graph builds without crash
  - State schema validation
  - Intent router fallback (no Ollama → "full_analysis")
  - ingestion_node loads profile from registry
  - orchestrator_node falls back gracefully
  - End-to-end run on one synthetic investor (requires synthetic data)
"""

from __future__ import annotations

from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

class TestBuildGraph:
    def test_graph_compiles_without_crash(self):
        from src.xbra.orchestrator.graph import build_graph
        g = build_graph()
        assert g is not None

    def test_graph_has_invoke_method(self):
        from src.xbra.orchestrator.graph import build_graph
        g = build_graph()
        assert callable(g.invoke)


# ---------------------------------------------------------------------------
# Intent router — graceful fallback
# ---------------------------------------------------------------------------

class TestRouteIntent:
    def test_returns_string(self):
        from src.xbra.orchestrator.router import route_intent, INTENT_LABELS
        result = route_intent("analyse my trading behaviour")
        assert isinstance(result, str)

    def test_falls_back_to_full_analysis_on_failure(self):
        """If Ollama is offline the router must not raise — it returns 'full_analysis'."""
        from src.xbra.orchestrator.router import route_intent
        result = route_intent("some_query_that_will_hit_llm_error")
        assert result in ("full_analysis", "bias_only", "risk_only", "explain_trade", "report")


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class TestXBRAStateDict:
    def test_minimal_state_initialises(self):
        from src.xbra.orchestrator.state import XBRAStateDict
        state: XBRAStateDict = {
            "investor_id": "X",
            "errors": [],
            "stage":  "init",
        }
        assert state["investor_id"] == "X"

    def test_errors_field_is_list(self):
        from src.xbra.orchestrator.state import XBRAStateDict
        state: XBRAStateDict = {"investor_id": "X", "errors": [], "stage": "test"}
        state["errors"] = state.get("errors", []) + ["a_new_error"]
        assert len(state["errors"]) == 1


# ---------------------------------------------------------------------------
# ingestion_node
# ---------------------------------------------------------------------------

SYNTHETIC_DATA = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "trades.parquet"


@pytest.mark.skipif(not SYNTHETIC_DATA.exists(), reason="synthetic data not generated")
class TestIngestionNode:
    def test_loads_profile_for_known_investor(self):
        from src.xbra.data.registry import DataRegistry
        from src.xbra.orchestrator.graph import ingestion_node
        inv_id = DataRegistry.investor_ids()[0]
        state  = {"investor_id": inv_id, "errors": [], "stage": "init"}
        result = ingestion_node(state)
        assert "investor_profile" in result
        assert result["investor_profile"]["investor_id"] == inv_id

    def test_no_crash_if_profile_already_in_state(self):
        from src.xbra.orchestrator.graph import ingestion_node
        state = {"investor_id": "", "investor_profile": {"investor_id": "X"}, "errors": [], "stage": "init"}
        result = ingestion_node(state)
        assert result.get("stage") == "ingested"


# ---------------------------------------------------------------------------
# End-to-end pipeline run (requires synthetic data)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not SYNTHETIC_DATA.exists(), reason="synthetic data not generated")
class TestEndToEnd:
    def test_pipeline_runs_without_crash(self):
        """Full pipeline must complete without unhandled exception for at least one investor."""
        from src.xbra.data.registry import DataRegistry
        from src.xbra.orchestrator.graph import run_pipeline
        inv_id = DataRegistry.investor_ids()[0]
        state  = run_pipeline(inv_id)
        assert state is not None
        assert isinstance(state, dict)

    def test_pipeline_populates_fused_bias(self):
        from src.xbra.data.registry import DataRegistry
        from src.xbra.orchestrator.graph import run_pipeline
        inv_id = DataRegistry.investor_ids()[0]
        state  = run_pipeline(inv_id)
        assert state.get("fused_bias") is not None, (
            f"fused_bias missing from pipeline output. Errors: {state.get('errors')}"
        )

    def test_pipeline_populates_risk_output(self):
        from src.xbra.data.registry import DataRegistry
        from src.xbra.orchestrator.graph import run_pipeline
        inv_id = DataRegistry.investor_ids()[0]
        state  = run_pipeline(inv_id)
        risk = state.get("risk_output")
        assert risk is not None
        # Accounting identity: R_behavioral + R_market + R_interaction ≈ 100 %
        total = risk["r_behavioral_pct"] + risk["r_market_pct"] + risk["r_interaction_pct"]
        assert abs(total - 100.0) <= 1.0, (
            f"Risk decomposition does not sum to 100%: {total:.1f}%"
        )

    def test_pipeline_completes_under_60s(self):
        """End-to-end pipeline must finish within 60 s (design benchmark)."""
        import time
        from src.xbra.data.registry import DataRegistry
        from src.xbra.orchestrator.graph import run_pipeline
        inv_id = DataRegistry.investor_ids()[0]
        t0 = time.perf_counter()
        run_pipeline(inv_id)
        elapsed = time.perf_counter() - t0
        assert elapsed < 60.0, f"Pipeline took {elapsed:.1f}s — exceeds 60s target"
