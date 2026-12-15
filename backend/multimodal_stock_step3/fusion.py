from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def evaluate_dataset(csv_path: str | Path) -> dict:
    """Evaluate supplied, timestamp-ordered labeled features. No labels are fabricated."""
    frame = pd.read_csv(csv_path)
    if "target" not in frame or len(frame) < 30:
        return {"available": False, "reason": "At least 30 labeled rows and a target column are required", "rows": len(frame)}
    feature_sets = {
        "F0": ["mu_ret", "sigma_vol", "p_up_kit", "q05", "q25", "q75", "q95"],
        "F1": ["s_ext", "disagreement", "confidence_ext", "news_count"],
        "F2": ["mu_ret", "sigma_vol", "p_up_kit", "q05", "q25", "q75", "q95", "s_ext", "disagreement", "confidence_ext", "news_count"],
        "F3": ["mu_ret", "sigma_vol", "p_up_kit", "q05", "q25", "q75", "q95", "s_ext", "disagreement", "confidence_ext", "news_count", "gap", "body", "volume_ratio"],
    }
    target = pd.to_numeric(frame["target"], errors="coerce")
    split = int(len(frame) * 0.7)
    results = {}
    for name, columns in feature_sets.items():
        available = [column for column in columns if column in frame]
        if not available:
            continue
        matrix = frame[available].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        train_mask = matrix.iloc[:split].notna().all(axis=1) & target.iloc[:split].notna()
        test_mask = matrix.iloc[split:].notna().all(axis=1) & target.iloc[split:].notna()
        if train_mask.sum() < 10 or test_mask.sum() < 5:
            results[name] = {"available": False, "reason": "Insufficient complete rows in chronological split"}
            continue
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge
        from sklearn.metrics import roc_auc_score, brier_score_loss
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        model = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=1.0))
        model.fit(matrix.iloc[:split][train_mask], target.iloc[:split][train_mask])
        predictions = model.predict(matrix.iloc[split:][test_mask])
        truth = target.iloc[split:][test_mask].to_numpy()
        probabilities = 1 / (1 + np.exp(-np.clip(predictions, -30, 30)))
        binary = truth > 0
        results[name] = {"available": True, "features": available, "train_rows": int(train_mask.sum()), "test_rows": int(test_mask.sum()),
                         "direction_accuracy": float(((predictions > 0) == binary).mean()),
                         "rank_ic": float(pd.Series(predictions).corr(pd.Series(truth), method="spearman")),
                         "auc": float(roc_auc_score(binary, probabilities)) if len(np.unique(binary)) == 2 else None,
                         "brier": float(brier_score_loss(binary, probabilities))}
    return {"available": any(value.get("available") for value in results.values()), "rows": len(frame),
            "split": "chronological 70/30; one fixed split", "models": results,
            "gate_model": "not trained without validated labeled data"}


def save_metrics(metrics: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
