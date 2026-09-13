"""Phase 7 — SHAP stability analysis for the paper (Table 2).

Measures how consistently each SHAP feature identifies each bias
across rolling time windows for every synthetic investor.

Stability threshold: ≥80% of windows (SHAP_STABILITY_THRESHOLD in settings.py).
Only biases meeting the threshold are surfaced in the final explanation.

Output table columns:
  [bias, mean_top3_fraction, pct_stable_investors, n_investors]
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from config.settings import ROLLING_WINDOW_DAYS, SHAP_STABILITY_THRESHOLD


def compute_stability_table(
    investor_ids: List[str],
    window_days: int = ROLLING_WINDOW_DAYS,
) -> pd.DataFrame:
    """For each investor compute per-bias SHAP stability across rolling windows.

    Returns DataFrame with columns:
        [investor_id, bias, top3_fraction, stable]
    """
    from src.xbra.agents.behavior_agent import BIAS_FEATURE_COLS, engineer_features, train_or_load_bias_classifier
    from src.xbra.explainability.shap_layer import check_shap_stability
    from src.xbra.ingestion.loaders import load_from_parquet
    from config.settings import SYNTHETIC_DIR

    try:
        bundle = train_or_load_bias_classifier()
        if bundle is None:
            return pd.DataFrame(columns=["investor_id", "bias", "top3_fraction", "stable"])
        model = bundle["booster"]
        feat_names = bundle["feat_cols"]
    except Exception:
        return pd.DataFrame(columns=["investor_id", "bias", "top3_fraction", "stable"])

    rows: list[dict] = []

    for inv_id in investor_ids:
        try:
            profile, _ = load_from_parquet(inv_id, SYNTHETIC_DIR / "trades.parquet")
            trades = [t.model_dump() for t in profile.trades]

            features = engineer_features(profile)
            # Build feature vector matching the bias classifier's expected columns
            feature_row = {n: features.get(n, 0.0) for n in feat_names}
            feature_df  = pd.DataFrame([feature_row])
            trades_df   = pd.DataFrame(trades)

            stability = check_shap_stability(
                model, feature_df, trades_df, window_days, SHAP_STABILITY_THRESHOLD
            )

            for bias_name, frac in stability.items():
                rows.append({
                    "investor_id":    inv_id,
                    "bias":           bias_name,
                    "top3_fraction":  round(float(frac), 4),
                    "stable":         frac >= SHAP_STABILITY_THRESHOLD,
                })
        except Exception:
            continue

    if not rows:
        return pd.DataFrame(columns=["investor_id", "bias", "top3_fraction", "stable"])
    return pd.DataFrame(rows)


def summarize_stability(stability_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-investor stability across all investors.

    Returns DataFrame with columns:
        [bias, mean_top3_fraction, pct_stable_investors, n_investors]
    """
    if stability_df.empty:
        return pd.DataFrame(
            columns=["bias", "mean_top3_fraction", "pct_stable_investors", "n_investors"]
        )

    summary = (
        stability_df
        .groupby("bias")
        .agg(
            mean_top3_fraction  = ("top3_fraction", "mean"),
            pct_stable_investors= ("stable",        "mean"),
            n_investors         = ("investor_id",   "nunique"),
        )
        .reset_index()
    )
    summary["mean_top3_fraction"]   = summary["mean_top3_fraction"].round(3)
    summary["pct_stable_investors"] = summary["pct_stable_investors"].round(3)
    return summary.sort_values("mean_top3_fraction", ascending=False).reset_index(drop=True)
