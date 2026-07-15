from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from train_baseline import engineer_features


ROOT = Path(__file__).resolve().parent


def main() -> None:
    train = pd.read_csv(ROOT / "train.csv")
    test = pd.read_csv(ROOT / "test.csv")
    _, test_features, _ = engineer_features(train, test)

    model_paths = sorted(
        (ROOT / "artifacts" / "models").glob("seed_*_fold_*.cbm")
    )
    if len(model_paths) != 15:
        raise RuntimeError(f"Expected 15 fold models, found {len(model_paths)}")

    fold_probabilities = []
    for path in model_paths:
        model = CatBoostClassifier()
        model.load_model(str(path))
        fold_probabilities.append(model.predict_proba(test_features)[:, 1])
    probabilities = np.mean(fold_probabilities, axis=0)

    with (ROOT / "artifacts" / "metrics.json").open(encoding="utf-8") as file:
        metrics = json.load(file)
    threshold = metrics["decision_threshold"]
    predictions = (probabilities >= threshold).astype(int)

    submission = pd.read_csv(ROOT / "submission.csv")
    sample = pd.read_csv(ROOT / "gender_submission.csv")
    if not np.array_equal(
        test["PassengerId"].to_numpy(), submission["PassengerId"].to_numpy()
    ):
        raise RuntimeError("PassengerId order differs between test and submission")
    if not np.array_equal(predictions, submission["Survived"].to_numpy()):
        raise RuntimeError("Fresh predictions differ from submission.csv")

    confidence = np.maximum(probabilities, 1.0 - probabilities)
    diagnostics = pd.DataFrame(
        {
            "PassengerId": test["PassengerId"],
            "survival_probability": probabilities,
            "Survived": predictions,
            "confidence": confidence,
        }
    )
    output_path = ROOT / "artifacts" / "test_predictions.csv"
    diagnostics.to_csv(output_path, index=False)

    summary = {
        "models_loaded": len(model_paths),
        "rows_predicted": len(predictions),
        "matches_submission": True,
        "decision_threshold": threshold,
        "predicted_survivors": int(predictions.sum()),
        "predicted_non_survivors": int((1 - predictions).sum()),
        "predicted_survival_rate": float(predictions.mean()),
        "mean_probability": float(probabilities.mean()),
        "probability_min": float(probabilities.min()),
        "probability_max": float(probabilities.max()),
        "mean_confidence": float(confidence.mean()),
        "confidence_ge_0_8": int((confidence >= 0.8).sum()),
        "confidence_ge_0_9": int((confidence >= 0.9).sum()),
        "agreement_with_gender_sample": float(
            (predictions == sample["Survived"].to_numpy()).mean()
        ),
        "disagreements_with_gender_sample": int(
            (predictions != sample["Survived"].to_numpy()).sum()
        ),
        "oof_accuracy_tuned": metrics["oof_accuracy_tuned"],
        "oof_roc_auc": metrics["oof_roc_auc"],
        "diagnostics_file": str(output_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
