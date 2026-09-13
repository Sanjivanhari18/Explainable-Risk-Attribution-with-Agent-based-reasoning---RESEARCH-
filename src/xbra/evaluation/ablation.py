"""Phase 7 — Ablation study (H3: agent-based decomposition beats monolithic baseline).

Runs 5 experimental conditions:
  1. full_pipeline  — all 4 agents (reference); reads from pipeline_results.csv if present
  2. no_behavior    — Behavior Agent replaced by a neutral zero-score output
  3. no_market      — Market Agent replaced by a neutral output (no regime context)
  4. no_strategy    — Strategy Agent replaced by a neutral output (no archetype adjustment)
  5. monolithic_xgb — single XGBoost on raw behavioral features (no agent decomposition)

For each condition: predict bias for every investor, compare to ground-truth label,
report macro-F1 and wall-clock runtime.  Outputs Table 3 of the paper.
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

CONDITIONS = [
    "full_pipeline",
    "no_behavior",
    "no_market",
    "no_strategy",
    "monolithic_xgb",
]


# ---------------------------------------------------------------------------
# Neutral agent output factories
# ---------------------------------------------------------------------------

def _neutral_behavior(investor_id: str) -> dict:
    from src.xbra.schemas import BehaviorAgentOutput
    return BehaviorAgentOutput(
        investor_id=investor_id,
        loss_aversion_score=0.0,
        overconfidence_score=0.0,
        herding_score=0.0,
        disposition_score=0.0,
        features={},
    ).model_dump()


def _neutral_market(investor_id: str) -> dict:
    from src.xbra.schemas import MarketAgentOutput
    return MarketAgentOutput(
        investor_id=investor_id,
        confidence=0.5,
    ).model_dump()


def _neutral_strategy(investor_id: str) -> dict:
    from src.xbra.schemas import StrategyAgentOutput, StrategyArchetype
    return StrategyAgentOutput(
        investor_id=investor_id,
        archetype=StrategyArchetype.SWING_TRADER,
        consistency_flag=True,
        turnover_rate=0.0,
        sector_herfindahl=0.0,
        archetype_oscillation=False,
    ).model_dump()


# ---------------------------------------------------------------------------
# Single-investor prediction under one condition
# ---------------------------------------------------------------------------

def _predict_one(inv_id: str, condition: str) -> Optional[str]:
    """Return predicted_bias string for inv_id under the given ablation condition.

    Returns None on any unrecoverable error.
    """
    from src.xbra.ingestion.loaders import load_from_parquet
    from config.settings import SYNTHETIC_DIR

    try:
        profile, _ = load_from_parquet(inv_id, SYNTHETIC_DIR / "trades.parquet")
    except Exception:
        return None

    state: dict = {
        "investor_id": inv_id,
        "investor_profile": profile.model_dump(),
        "errors": [],
        "stage": "init",
    }

    # ── Behavior Agent ──────────────────────────────────────────────────────
    if condition == "no_behavior":
        state["behavior_output"] = _neutral_behavior(inv_id)
    else:
        try:
            from src.xbra.agents.behavior_agent import behavior_node
            state.update(behavior_node(state))
        except Exception:
            state["behavior_output"] = _neutral_behavior(inv_id)

    # ── Market Agent ────────────────────────────────────────────────────────
    if condition == "no_market":
        state["market_output"] = _neutral_market(inv_id)
    else:
        try:
            from src.xbra.agents.market_agent import market_node
            state.update(market_node(state))
        except Exception:
            state["market_output"] = _neutral_market(inv_id)

    # ── Strategy Agent ──────────────────────────────────────────────────────
    if condition == "no_strategy":
        state["strategy_output"] = _neutral_strategy(inv_id)
    else:
        try:
            from src.xbra.agents.strategy_agent import strategy_node
            state.update(strategy_node(state))
        except Exception:
            state["strategy_output"] = _neutral_strategy(inv_id)

    # ── Signal Fusion ───────────────────────────────────────────────────────
    try:
        from src.xbra.fusion.signal_fusion import fusion_node
        state.update(fusion_node(state))
    except Exception:
        return "neutral"

    fused = state.get("fused_bias") or {}
    return fused.get("predicted_bias", "neutral")


# ---------------------------------------------------------------------------
# Condition runners
# ---------------------------------------------------------------------------

def _run_pipeline_condition(
    investor_ids: List[str],
    condition: str,
) -> Tuple[List[str], List[str], float]:
    """Run one ablation condition. Returns (y_true, y_pred, runtime_sec)."""
    from src.xbra.data.registry import DataRegistry
    from sklearn.metrics import f1_score   # noqa: F401 — ensure installed

    gt = DataRegistry.ground_truth().set_index("investor_id")

    # For "full_pipeline", prefer pre-computed results to avoid re-running
    if condition == "full_pipeline":
        from config.settings import DATA_DIR
        results_path = DATA_DIR / "paper_results" / "pipeline_results.csv"
        if results_path.exists():
            df = pd.read_csv(results_path)
            merged = df.merge(
                DataRegistry.ground_truth(), on="investor_id"
            )
            if not merged.empty and "predicted_bias" in merged.columns:
                y_true = merged["ground_truth_bias"].tolist()
                y_pred = merged["predicted_bias"].tolist()
                return y_true, y_pred, 0.0

    t0 = time.perf_counter()
    y_true, y_pred = [], []
    for inv_id in investor_ids:
        if inv_id not in gt.index:
            continue
        pred = _predict_one(inv_id, condition)
        if pred is not None:
            y_true.append(str(gt.loc[inv_id, "ground_truth_bias"]))
            y_pred.append(pred)

    runtime = time.perf_counter() - t0
    return y_true, y_pred, round(runtime, 1)


# ---------------------------------------------------------------------------
# Monolithic XGBoost baseline (H3 reference)
# ---------------------------------------------------------------------------

def monolithic_xgb_baseline(investor_ids: List[str]) -> dict:
    """Single XGBoost trained on raw behavioural features — no agent decomposition.

    Uses 5-fold cross-validation (same 60-investor population) so the metric is
    comparable to the full-pipeline condition without data-leakage.
    """
    import numpy as np
    from src.xbra.data.registry import DataRegistry
    from src.xbra.agents.behavior_agent import BIAS_FEATURE_COLS, engineer_features
    from src.xbra.ingestion.loaders import load_from_parquet
    from config.settings import SYNTHETIC_DIR

    try:
        import xgboost as xgb
        from sklearn.preprocessing import LabelEncoder
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import f1_score
    except ImportError:
        raise RuntimeError("xgboost / scikit-learn not installed")

    gt = DataRegistry.ground_truth().set_index("investor_id")
    feat_rows, labels = [], []

    for inv_id in investor_ids:
        if inv_id not in gt.index:
            continue
        try:
            profile, _ = load_from_parquet(inv_id, SYNTHETIC_DIR / "trades.parquet")
            feat = engineer_features(profile)
            feat_rows.append(feat)
            labels.append(str(gt.loc[inv_id, "ground_truth_bias"]))
        except Exception:
            continue

    if len(feat_rows) < 6:
        return {"macro_f1": 0.0, "y_true": [], "y_pred": []}

    df = pd.DataFrame(feat_rows)[BIAS_FEATURE_COLS].fillna(0)
    le = LabelEncoder()
    y  = le.fit_transform(labels)
    n_classes = len(le.classes_)

    skf = StratifiedKFold(n_splits=min(5, len(set(labels))), shuffle=True, random_state=42)
    all_preds = np.zeros_like(y)

    for tr_idx, va_idx in skf.split(df.values, y):
        model = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=n_classes,
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric="mlogloss",
            verbosity=0,
        )
        model.fit(df.iloc[tr_idx].values, y[tr_idx])
        all_preds[va_idx] = model.predict(df.iloc[va_idx].values)

    macro_f1 = float(f1_score(y, all_preds, average="macro", zero_division=0))
    y_pred_labels = le.inverse_transform(all_preds).tolist()

    return {"macro_f1": round(macro_f1, 3), "y_true": labels, "y_pred": y_pred_labels}


# ---------------------------------------------------------------------------
# Main ablation runner
# ---------------------------------------------------------------------------

def run_ablation(investor_ids: List[str]) -> pd.DataFrame:
    """Run all ablation conditions and return results DataFrame.

    Columns: [condition, macro_f1, n_investors, runtime_sec]
    """
    try:
        from sklearn.metrics import f1_score
    except ImportError:
        raise RuntimeError("scikit-learn not installed — run: pip install scikit-learn")

    rows = []

    for condition in CONDITIONS:
        t0 = time.perf_counter()

        if condition == "monolithic_xgb":
            result = monolithic_xgb_baseline(investor_ids)
            macro_f1   = result["macro_f1"]
            n_investors = len(result["y_true"])
            runtime    = round(time.perf_counter() - t0, 1)
        else:
            y_true, y_pred, runtime = _run_pipeline_condition(investor_ids, condition)
            if not y_true:
                macro_f1 = 0.0
                n_investors = 0
            else:
                macro_f1 = round(
                    float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 3
                )
                n_investors = len(y_true)

        rows.append({
            "condition":    condition,
            "macro_f1":     macro_f1,
            "n_investors":  n_investors,
            "runtime_sec":  runtime,
        })

    return pd.DataFrame(rows)
