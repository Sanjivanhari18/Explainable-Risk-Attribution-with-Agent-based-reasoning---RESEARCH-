"""Phase 7 — Generate all paper result tables as CSV + LaTeX.

Tables produced:
  Table 1: Bias classification (precision / recall / F1 per class)
  Table 2: SHAP feature stability across rolling windows
  Table 3: Ablation study — macro-F1 per agent-removal condition
  Table 4: Risk decomposition per market regime (H2)
  Table 5: Runtime / latency per pipeline stage

Run:
    python -m src.xbra.evaluation.results_table --results data/paper_results/pipeline_results.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config.settings import DATA_DIR

OUTPUT_DIR = DATA_DIR / "paper_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    try:
        df.to_latex(OUTPUT_DIR / f"{name}.tex", index=False, float_format="%.3f")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Table 1 — Bias classification
# ---------------------------------------------------------------------------

def generate_table1(pipeline_results_path: str) -> pd.DataFrame:
    """Per-class precision / recall / F1 — tests H1 (behavioral features work)."""
    from src.xbra.evaluation.metrics import run_bias_classification_eval
    df = run_bias_classification_eval(pipeline_results_path)
    _save(df, "table1_bias_classification")
    return df


# ---------------------------------------------------------------------------
# Table 2 — SHAP stability
# ---------------------------------------------------------------------------

def generate_table2(investor_ids: list[str]) -> pd.DataFrame:
    """SHAP feature consistency across rolling windows.

    Answers: how reliably do the top SHAP features identify each bias type?
    Non-trivial pass rate (1%–99%) is the expected finding.
    """
    from src.xbra.evaluation.shap_stability import compute_stability_table, summarize_stability
    detail_df  = compute_stability_table(investor_ids)
    summary_df = summarize_stability(detail_df)
    _save(summary_df, "table2_shap_stability")
    _save(detail_df, "table2_shap_stability_detail")
    return summary_df


# ---------------------------------------------------------------------------
# Table 3 — Ablation (H3)
# ---------------------------------------------------------------------------

def generate_table3(investor_ids: list[str]) -> pd.DataFrame:
    """Ablation study — impact of removing each agent on macro-F1."""
    from src.xbra.evaluation.ablation import run_ablation
    df = run_ablation(investor_ids)
    _save(df, "table3_ablation")
    return df


# ---------------------------------------------------------------------------
# Table 4 — Regime-conditioned decomposition (H2)
# ---------------------------------------------------------------------------

def generate_table4(pipeline_results_path: str) -> pd.DataFrame:
    """H2: does behavioral risk attribution vary across market regimes?

    Reads regime_decomposition from each investor's risk output (stored in
    pipeline_results if the runner recorded it), or re-computes from risk agent.
    """
    from src.xbra.data.registry import DataRegistry
    from src.xbra.agents.risk_agent import train_or_load_risk_model, build_feature_row
    from src.xbra.agents.risk_agent import _compute_market_features_from_cache, compute_standard_metrics
    from src.xbra.agents.behavior_agent import engineer_features
    from src.xbra.ingestion.loaders import load_from_parquet
    from config.settings import SYNTHETIC_DIR
    from src.xbra.schemas import MarketRegime

    try:
        model, feat_names = train_or_load_risk_model()
    except Exception:
        return pd.DataFrame(columns=["regime", "r_behavioral_pct", "r_market_pct",
                                     "r_interaction_pct", "n_investors"])

    regime_rows: dict[str, list] = {
        MarketRegime.BULL.value:     [],
        MarketRegime.BEAR.value:     [],
        MarketRegime.SIDEWAYS.value: [],
    }

    for inv_id in DataRegistry.investor_ids():
        try:
            profile, _ = load_from_parquet(inv_id, SYNTHETIC_DIR / "trades.parquet")
            trades   = [t.model_dump() for t in profile.trades]
            feat     = engineer_features(profile)
            mkt_feat = _compute_market_features_from_cache(trades)

            feature_row = {**feat, **mkt_feat}

            # Per-regime decomposition
            from src.xbra.agents.risk_agent import regime_conditioned_decomp
            from src.xbra.agents.market_agent import market_node
            # Build minimal market context from cached prices
            regime_labels: dict[str, str] = {}
            for t in trades:
                # Use same rolling regime logic as risk agent cache function
                regime_labels[t["trade_id"]] = mkt_feat.get(
                    "pct_bull", 0.33) > 0.5 and MarketRegime.BULL.value or (
                    mkt_feat.get("pct_bear", 0) > 0.4 and MarketRegime.BEAR.value or
                    MarketRegime.SIDEWAYS.value)

            reg_decomp = regime_conditioned_decomp(
                trades, feat, {}, regime_labels, model, feat_names
            )
            for regime, vals in reg_decomp.items():
                regime_key = regime.value if hasattr(regime, "value") else str(regime)
                if regime_key in regime_rows:
                    regime_rows[regime_key].append(vals)
        except Exception:
            continue

    summary_rows = []
    for regime, vals_list in regime_rows.items():
        if not vals_list:
            continue
        avg_beh = round(float(pd.Series([v.get("r_behavioral_pct", 0) for v in vals_list]).mean()), 1)
        avg_mkt = round(float(pd.Series([v.get("r_market_pct", 0) for v in vals_list]).mean()), 1)
        avg_int = round(float(pd.Series([v.get("r_interaction_pct", 0) for v in vals_list]).mean()), 1)
        summary_rows.append({
            "regime":           regime,
            "r_behavioral_pct": avg_beh,
            "r_market_pct":     avg_mkt,
            "r_interaction_pct":avg_int,
            "n_investors":      len(vals_list),
        })

    df = pd.DataFrame(summary_rows)
    if not df.empty:
        _save(df, "table4_regime_decomposition")
    return df


# ---------------------------------------------------------------------------
# Table 5 — Latency
# ---------------------------------------------------------------------------

def generate_table5() -> pd.DataFrame:
    """Pipeline stage latency (avg / max ms) from the SQLite audit log."""
    try:
        from src.xbra.utils.sqlite_logger import latency_stats
        stats = latency_stats()
        if not stats:
            return pd.DataFrame(columns=["module", "calls", "avg_ms", "max_ms"])
        rows = [
            {"module": k, "calls": v["calls"], "avg_ms": v["avg_ms"], "max_ms": v["max_ms"]}
            for k, v in stats.items()
        ]
        df = pd.DataFrame(rows).sort_values("avg_ms", ascending=False).reset_index(drop=True)
        _save(df, "table5_latency")
        return df
    except Exception:
        return pd.DataFrame(columns=["module", "calls", "avg_ms", "max_ms"])


# ---------------------------------------------------------------------------
# Generate all tables
# ---------------------------------------------------------------------------

def generate_all(pipeline_results_path: str) -> None:
    """Run every table-generation function and save to OUTPUT_DIR."""
    from src.xbra.data.registry import DataRegistry

    investor_ids = DataRegistry.investor_ids()
    print(f"Generating paper result tables for {len(investor_ids)} investors …")

    print("  Table 1 — Bias classification …")
    t1 = generate_table1(pipeline_results_path)
    print(f"    macro-F1 = {t1[t1['class']=='macro avg']['f1'].values[0] if not t1.empty else '?':.3f}")

    print("  Table 2 — SHAP stability …")
    generate_table2(investor_ids)

    print("  Table 3 — Ablation study …")
    t3 = generate_table3(investor_ids)
    print(t3.to_string(index=False))

    print("  Table 4 — Regime decomposition …")
    generate_table4(pipeline_results_path)

    print("  Table 5 — Latency …")
    generate_table5()

    print(f"\nAll tables saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True,
                        help="Path to pipeline_results.csv (investor_id, predicted_bias)")
    args = parser.parse_args()
    generate_all(args.results)
