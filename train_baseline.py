from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parent
DEFAULT_SEEDS = (42, 2026, 3407)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a feature-engineered multi-GPU CatBoost Titanic baseline."
    )
    parser.add_argument("--train", type=Path, default=ROOT / "train.csv")
    parser.add_argument("--test", type=Path, default=ROOT / "test.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument(
        "--submission", type=Path, default=ROOT / "submission.csv"
    )
    parser.add_argument("--devices", default="0:1:2:3")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--iterations", type=int, default=3000)
    return parser.parse_args()


def validate_raw_data(train: pd.DataFrame, test: pd.DataFrame) -> None:
    required = {
        "PassengerId",
        "Pclass",
        "Name",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Ticket",
        "Fare",
        "Cabin",
        "Embarked",
    }
    missing_train = required.union({"Survived"}) - set(train.columns)
    missing_test = required - set(test.columns)
    if missing_train or missing_test:
        raise ValueError(
            f"Missing columns: train={sorted(missing_train)}, "
            f"test={sorted(missing_test)}"
        )
    if train["PassengerId"].duplicated().any():
        raise ValueError("train.csv contains duplicate PassengerId values")
    if test["PassengerId"].duplicated().any():
        raise ValueError("test.csv contains duplicate PassengerId values")
    if not set(train["Survived"].unique()).issubset({0, 1}):
        raise ValueError("Survived must be binary")


def normalize_title(title: str) -> str:
    aliases = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
    title = aliases.get(title, title)
    common = {"Mr", "Miss", "Mrs", "Master"}
    return title if title in common else "Rare"


def ticket_prefix(ticket: str) -> str:
    prefix = re.sub(r"\d", "", ticket.upper())
    prefix = re.sub(r"[\s./]+", "", prefix)
    return prefix or "NUMERIC"


def engineer_features(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Create target-free features using the combined passenger manifest."""
    all_data = pd.concat(
        [train.drop(columns="Survived"), test], axis=0, ignore_index=True
    ).copy()

    all_data["Title"] = (
        all_data["Name"]
        .str.extract(r",\s*([^.]*)\.", expand=False)
        .fillna("Unknown")
        .map(normalize_title)
    )
    all_data["Surname"] = (
        all_data["Name"]
        .str.split(",", n=1)
        .str[0]
        .str.upper()
        .str.replace(r"[^A-Z]", "", regex=True)
        .replace("", "UNKNOWN")
    )
    all_data["NameLength"] = all_data["Name"].str.len()

    all_data["FamilySize"] = all_data["SibSp"] + all_data["Parch"] + 1
    all_data["IsAlone"] = (all_data["FamilySize"] == 1).astype(int)
    all_data["FamilySizeBand"] = pd.cut(
        all_data["FamilySize"],
        bins=[0, 1, 4, 7, np.inf],
        labels=["Alone", "Small", "Medium", "Large"],
    ).astype(str)
    all_data["FamilyGroup"] = np.where(
        all_data["FamilySize"] > 1,
        all_data["Surname"] + "_" + all_data["FamilySize"].astype(str),
        "SINGLETON",
    )
    family_counts = all_data["FamilyGroup"].value_counts()
    all_data["FamilyManifestSize"] = (
        all_data["FamilyGroup"].map(family_counts).astype(int)
    )

    all_data["TicketClean"] = (
        all_data["Ticket"]
        .astype(str)
        .str.upper()
        .str.replace(r"[\s./]+", "", regex=True)
    )
    all_data["TicketPrefix"] = all_data["Ticket"].astype(str).map(ticket_prefix)
    ticket_counts = all_data["TicketClean"].value_counts()
    all_data["TicketGroupSize"] = (
        all_data["TicketClean"].map(ticket_counts).astype(int)
    )

    all_data["CabinDeck"] = (
        all_data["Cabin"].fillna("U").astype(str).str[0].str.upper()
    )
    all_data["CabinCount"] = (
        all_data["Cabin"].fillna("").astype(str).str.split().str.len()
    )
    all_data["HasCabin"] = all_data["Cabin"].notna().astype(int)

    all_data["AgeMissing"] = all_data["Age"].isna().astype(int)
    all_data["FareMissing"] = all_data["Fare"].isna().astype(int)
    all_data["AgeBand"] = pd.cut(
        all_data["Age"],
        bins=[-np.inf, 5, 12, 16, 25, 40, 60, np.inf],
        labels=["Baby", "Child", "Teen", "YoungAdult", "Adult", "Middle", "Senior"],
    ).astype(str)
    all_data["FareBand"] = pd.cut(
        all_data["Fare"],
        bins=[-np.inf, 7.91, 14.454, 31.0, 99.0, np.inf],
        labels=["VeryLow", "Low", "Medium", "High", "VeryHigh"],
    ).astype(str)
    all_data["FarePerPerson"] = all_data["Fare"] / all_data["TicketGroupSize"]
    all_data["Child"] = (all_data["Age"] < 16).astype(int)
    all_data["Mother"] = (
        (all_data["Sex"] == "female")
        & (all_data["Parch"] > 0)
        & (all_data["Age"] > 18)
        & (all_data["Title"] != "Miss")
    ).astype(int)
    all_data["WomanOrBoy"] = (
        (all_data["Sex"] == "female") | (all_data["Age"] < 16)
    ).astype(int)
    all_data["PclassCat"] = all_data["Pclass"].astype(str)

    categorical = [
        "PclassCat",
        "Sex",
        "Embarked",
        "Title",
        "Surname",
        "FamilySizeBand",
        "FamilyGroup",
        "TicketClean",
        "TicketPrefix",
        "CabinDeck",
        "AgeBand",
        "FareBand",
    ]
    for column in categorical:
        all_data[column] = (
            all_data[column]
            .astype("string")
            .fillna("Unknown")
            .replace({"nan": "Unknown"})
            .astype(str)
        )

    features = [
        "Pclass",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "Embarked",
        "Title",
        "Surname",
        "NameLength",
        "FamilySize",
        "IsAlone",
        "FamilySizeBand",
        "FamilyGroup",
        "FamilyManifestSize",
        "TicketClean",
        "TicketPrefix",
        "TicketGroupSize",
        "CabinDeck",
        "CabinCount",
        "HasCabin",
        "AgeMissing",
        "FareMissing",
        "AgeBand",
        "FareBand",
        "FarePerPerson",
        "Child",
        "Mother",
        "WomanOrBoy",
        "PclassCat",
    ]
    transformed = all_data[features].copy()
    train_features = transformed.iloc[: len(train)].reset_index(drop=True)
    test_features = transformed.iloc[len(train) :].reset_index(drop=True)
    return train_features, test_features, categorical


def model_params(
    seed: int, iterations: int, devices: str
) -> dict[str, object]:
    return {
        "loss_function": "Logloss",
        "eval_metric": "Logloss",
        "iterations": iterations,
        "learning_rate": 0.025,
        "depth": 6,
        "l2_leaf_reg": 8.0,
        "random_strength": 0.5,
        "bootstrap_type": "Bayesian",
        "bagging_temperature": 0.5,
        "border_count": 128,
        "one_hot_max_size": 10,
        "random_seed": seed,
        "task_type": "GPU",
        "devices": devices,
        "verbose": False,
        "allow_writing_files": False,
    }


def choose_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    thresholds = np.linspace(0.30, 0.70, 401)
    scores = np.asarray(
        [accuracy_score(y_true, probabilities >= value) for value in thresholds]
    )
    best_score = scores.max()
    candidates = thresholds[scores == best_score]
    return float(candidates[np.argmin(np.abs(candidates - 0.5))])


def train(args: argparse.Namespace) -> None:
    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    validate_raw_data(train_df, test_df)
    X, X_test, categorical = engineer_features(train_df, test_df)
    y = train_df["Survived"].astype(int)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = args.output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    oof_sum = np.zeros(len(train_df), dtype=float)
    oof_count = np.zeros(len(train_df), dtype=int)
    test_sum = np.zeros(len(test_df), dtype=float)
    fold_metrics: list[dict[str, object]] = []
    best_iterations: list[int] = []

    total_models = len(args.seeds) * args.folds
    completed = 0
    for seed in args.seeds:
        splitter = StratifiedKFold(
            n_splits=args.folds, shuffle=True, random_state=seed
        )
        for fold, (fit_idx, valid_idx) in enumerate(splitter.split(X, y), start=1):
            model = CatBoostClassifier(
                **model_params(seed + fold, args.iterations, args.devices)
            )
            model.fit(
                X.iloc[fit_idx],
                y.iloc[fit_idx],
                cat_features=categorical,
                eval_set=(X.iloc[valid_idx], y.iloc[valid_idx]),
                use_best_model=True,
                early_stopping_rounds=300,
            )
            valid_probability = model.predict_proba(X.iloc[valid_idx])[:, 1]
            test_probability = model.predict_proba(X_test)[:, 1]
            oof_sum[valid_idx] += valid_probability
            oof_count[valid_idx] += 1
            test_sum += test_probability

            best_iteration = max(model.get_best_iteration() + 1, 1)
            best_iterations.append(best_iteration)
            completed += 1
            metrics = {
                "seed": seed,
                "fold": fold,
                "accuracy": float(
                    accuracy_score(y.iloc[valid_idx], valid_probability >= 0.5)
                ),
                "roc_auc": float(
                    roc_auc_score(y.iloc[valid_idx], valid_probability)
                ),
                "log_loss": float(log_loss(y.iloc[valid_idx], valid_probability)),
                "best_iteration": best_iteration,
            }
            fold_metrics.append(metrics)
            model.save_model(str(model_dir / f"seed_{seed}_fold_{fold}.cbm"))
            print(
                f"[{completed:02d}/{total_models}] seed={seed} fold={fold} "
                f"accuracy={metrics['accuracy']:.4f} "
                f"auc={metrics['roc_auc']:.4f} "
                f"iteration={best_iteration}",
                flush=True,
            )

    if not np.all(oof_count == len(args.seeds)):
        raise RuntimeError("Every training row must receive one prediction per seed")
    oof_probability = oof_sum / oof_count
    test_probability = test_sum / total_models
    threshold = choose_threshold(y, oof_probability)

    final_iterations = int(np.median(best_iterations))
    final_model = CatBoostClassifier(
        **model_params(args.seeds[0], final_iterations, args.devices)
    )
    final_model.fit(X, y, cat_features=categorical)
    final_model.save_model(str(model_dir / "catboost_full.cbm"))

    feature_importance = pd.DataFrame(
        {
            "feature": X.columns,
            "importance": final_model.get_feature_importance(),
        }
    ).sort_values("importance", ascending=False)
    feature_importance.to_csv(
        args.output_dir / "feature_importance.csv", index=False
    )

    oof_frame = pd.DataFrame(
        {
            "PassengerId": train_df["PassengerId"],
            "Survived": y,
            "probability": oof_probability,
            "prediction_0_5": (oof_probability >= 0.5).astype(int),
            "prediction_tuned": (oof_probability >= threshold).astype(int),
        }
    )
    oof_frame.to_csv(args.output_dir / "oof_predictions.csv", index=False)

    submission = pd.DataFrame(
        {
            "PassengerId": test_df["PassengerId"],
            "Survived": (test_probability >= threshold).astype(int),
        }
    )
    if submission.shape != (len(test_df), 2):
        raise RuntimeError("Submission shape is invalid")
    if submission.isna().any().any():
        raise RuntimeError("Submission contains missing values")
    if not set(submission["Survived"].unique()).issubset({0, 1}):
        raise RuntimeError("Submission predictions must be binary")
    submission.to_csv(args.submission, index=False)

    gender_rule_accuracy = accuracy_score(y, (train_df["Sex"] == "female").astype(int))
    metrics = {
        "model": "CatBoostClassifier",
        "task_type": "GPU",
        "devices": args.devices,
        "features": X.shape[1],
        "folds": args.folds,
        "seeds": args.seeds,
        "ensemble_models": total_models,
        "iterations_limit": args.iterations,
        "early_stopping_metric": "Logloss",
        "final_model_iterations": final_iterations,
        "decision_threshold": threshold,
        "oof_accuracy_0_5": float(accuracy_score(y, oof_probability >= 0.5)),
        "oof_accuracy_tuned": float(
            accuracy_score(y, oof_probability >= threshold)
        ),
        "oof_roc_auc": float(roc_auc_score(y, oof_probability)),
        "oof_log_loss": float(log_loss(y, oof_probability)),
        "gender_rule_training_accuracy": float(gender_rule_accuracy),
        "predicted_survivors": int(submission["Survived"].sum()),
        "fold_metrics": fold_metrics,
        "versions": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "catboost": catboost.__version__,
        },
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    print("\nTraining complete")
    print(json.dumps({key: value for key, value in metrics.items() if key != "fold_metrics"}, indent=2))
    print(f"Submission: {args.submission}")


if __name__ == "__main__":
    train(parse_args())
