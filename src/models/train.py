import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data.schema import FEATURE_COLUMNS, TARGET_COLUMNS
from src.paths import MODELS_DIR, PROCESSED_FEATURES_PATH, REPORTS_DIR


def project_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(resolved)


TARGET_CONFIG = {
    "target_volatility_regime": {
        "model_file": "volatility_regime_model.joblib",
        "threshold_file_key": "volatility_threshold",
        "display_name": "Volatility Regime",
        "max_alert_rate": 0.35,
    },
    "target_spike_risk": {
        "model_file": "spike_risk_model.joblib",
        "threshold_file_key": "spike_threshold",
        "display_name": "Spike Risk",
        "max_alert_rate": 0.35,
    },
}


@dataclass
class SplitData:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def load_features(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing features file: {path}")
    data = pd.read_parquet(path)
    missing = set(FEATURE_COLUMNS + TARGET_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Features file is missing columns: {sorted(missing)}")
    return data


def clean_training_frame(data: pd.DataFrame) -> pd.DataFrame:
    clean = data.dropna(subset=FEATURE_COLUMNS + TARGET_COLUMNS).copy()
    clean[TARGET_COLUMNS] = clean[TARGET_COLUMNS].astype(int)
    return clean.sort_values("timestamp").reset_index(drop=True)


def chronological_split(
    data: pd.DataFrame, train_ratio: float = 0.6, validation_ratio: float = 0.2
) -> SplitData:
    n_rows = len(data)
    if n_rows < 100:
        raise ValueError(
            "Need at least 100 rows after feature cleanup for a meaningful split."
        )
    train_end = int(n_rows * train_ratio)
    validation_end = int(n_rows * (train_ratio + validation_ratio))
    return SplitData(
        train=data.iloc[:train_end].copy(),
        validation=data.iloc[train_end:validation_end].copy(),
        test=data.iloc[validation_end:].copy(),
    )


def make_xgb_model(y_train: pd.Series) -> XGBClassifier:
    positives = int(y_train.sum())
    negatives = int(len(y_train) - positives)
    scale_pos_weight = negatives / positives if positives else 1.0
    return XGBClassifier(
        n_estimators=180,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
    )


def choose_alert_threshold(
    y_true: pd.Series, probabilities: np.ndarray, max_alert_rate: float
) -> float:
    best = {"threshold": 0.5, "f1": -1.0}
    for threshold in np.arange(0.05, 0.96, 0.01):
        predictions = (probabilities >= threshold).astype(int)
        if predictions.mean() > max_alert_rate:
            continue
        _, _, f1, _ = precision_recall_fscore_support(
            y_true, predictions, average="binary", zero_division=0
        )
        if f1 > best["f1"]:
            best = {"threshold": float(threshold), "f1": float(f1)}
    return best["threshold"]


def evaluate_predictions(
    y_true: pd.Series, probabilities: np.ndarray, threshold: float
) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predictions, average="binary", zero_division=0
    )
    roc_auc = roc_auc_score(y_true, probabilities) if y_true.nunique() > 1 else None
    pr_auc = (
        average_precision_score(y_true, probabilities) if y_true.nunique() > 1 else None
    )
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": None if roc_auc is None else float(roc_auc),
        "pr_auc": None if pr_auc is None else float(pr_auc),
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).tolist(),
        "positive_rate": float(y_true.mean()),
    }


def train_baselines(x_train: pd.DataFrame, y_train: pd.Series) -> dict:
    models = {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        ),
    }
    for model in models.values():
        model.fit(x_train, y_train)
    return models


def predict_positive_probability(model, features: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    return model.decision_function(features)


def make_candidate_models(x_train: pd.DataFrame, y_train: pd.Series) -> dict:
    candidates = train_baselines(x_train, y_train)
    candidates["xgboost"] = make_xgb_model(y_train)
    candidates["xgboost"].fit(x_train, y_train)
    return candidates


def plot_precision_recall(
    target: str, y_true: pd.Series, probabilities: np.ndarray, output_dir: Path
) -> str:
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{target}_precision_recall.png"
    plt.figure(figsize=(8, 5))
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve: {target}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    return project_relative(output_path)


def train_target(
    target: str, splits: SplitData, models_dir: Path, reports_dir: Path
) -> dict:
    config = TARGET_CONFIG[target]
    x_train = splits.train[FEATURE_COLUMNS]
    y_train = splits.train[target]
    x_validation = splits.validation[FEATURE_COLUMNS]
    y_validation = splits.validation[target]
    x_test = splits.test[FEATURE_COLUMNS]
    y_test = splits.test[target]

    candidates = make_candidate_models(x_train, y_train)
    leaderboard = {}
    selected = {"name": None, "model": None, "threshold": 0.5, "validation_f1": -1.0}
    for name, candidate in candidates.items():
        validation_probabilities = predict_positive_probability(candidate, x_validation)
        threshold = choose_alert_threshold(
            y_validation, validation_probabilities, config["max_alert_rate"]
        )
        validation_metrics = evaluate_predictions(
            y_validation, validation_probabilities, threshold
        )
        test_metrics = evaluate_predictions(
            y_test, predict_positive_probability(candidate, x_test), threshold
        )
        leaderboard[name] = {
            "threshold": threshold,
            "validation": validation_metrics,
            "test": test_metrics,
        }
        if validation_metrics["f1"] > selected["validation_f1"]:
            selected = {
                "name": name,
                "model": candidate,
                "threshold": threshold,
                "validation_f1": validation_metrics["f1"],
            }

    model = selected["model"]
    threshold = selected["threshold"]
    model_path = models_dir / config["model_file"]
    joblib.dump(model, model_path)
    test_probabilities = predict_positive_probability(model, x_test)

    results = {
        "display_name": config["display_name"],
        "model_file": project_relative(model_path),
        "selected_model": selected["name"],
        "selected_threshold": threshold,
        "validation": leaderboard[selected["name"]]["validation"],
        "test": leaderboard[selected["name"]]["test"],
        "leaderboard": leaderboard,
        "precision_recall_plot": plot_precision_recall(
            target, y_test, test_probabilities, reports_dir
        ),
    }
    return results


def write_model_report(metrics: dict, output_path: Path) -> None:
    lines = [
        "# Crypto Market Risk Monitor - Model Report",
        "",
        "This report evaluates alert-rate-constrained classifiers for market risk monitoring. It is not a trading backtest and should not be read as financial advice.",
        "",
    ]
    for result in metrics["targets"].values():
        test = result["test"]
        lines.extend(
            [
                f"## {result['display_name']}",
                "",
                f"- Selected model: `{result['selected_model']}`",
                f"- Selected threshold: `{result['selected_threshold']:.2f}`",
                f"- Test precision: `{test['precision']:.3f}`",
                f"- Test recall: `{test['recall']:.3f}`",
                f"- Test F1: `{test['f1']:.3f}`",
                f"- Test PR-AUC: `{test['pr_auc']:.3f}`"
                if test["pr_auc"] is not None
                else "- Test PR-AUC: unavailable",
                f"- Test ROC-AUC: `{test['roc_auc']:.3f}`"
                if test["roc_auc"] is not None
                else "- Test ROC-AUC: unavailable",
                f"- Positive class rate: `{test['positive_rate']:.3f}`",
                f"- Confusion matrix `[tn, fp], [fn, tp]`: `{test['confusion_matrix']}`",
                "",
                "### Model Leaderboard",
                "",
            ]
        )
        for model_name, model_result in result["leaderboard"].items():
            baseline_metrics = model_result["test"]
            lines.append(
                f"- {model_name}: precision `{baseline_metrics['precision']:.3f}`, "
                f"recall `{baseline_metrics['recall']:.3f}`, F1 `{baseline_metrics['f1']:.3f}`"
            )
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def train_all(features_path: Path, models_dir: Path, reports_dir: Path) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    data = clean_training_frame(load_features(features_path))
    splits = chronological_split(data)
    metrics = {
        "features_path": project_relative(features_path),
        "feature_columns": FEATURE_COLUMNS,
        "splits": {
            "train_rows": len(splits.train),
            "validation_rows": len(splits.validation),
            "test_rows": len(splits.test),
        },
        "targets": {},
    }
    for target in TARGET_COLUMNS:
        metrics["targets"][target] = train_target(
            target, splits, models_dir, reports_dir
        )

    config = {
        "feature_columns": FEATURE_COLUMNS,
        "targets": {
            target: {
                "model_file": TARGET_CONFIG[target]["model_file"],
                "selected_model": metrics["targets"][target]["selected_model"],
                "threshold": metrics["targets"][target]["selected_threshold"],
                "display_name": TARGET_CONFIG[target]["display_name"],
            }
            for target in TARGET_COLUMNS
        },
    }
    (models_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (reports_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_model_report(metrics, reports_dir / "model_report.md")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train crypto market risk classifiers."
    )
    parser.add_argument("--features", type=Path, default=PROCESSED_FEATURES_PATH)
    parser.add_argument("--out", type=Path, default=MODELS_DIR)
    parser.add_argument("--reports", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()

    metrics = train_all(args.features, args.out, args.reports)
    print(json.dumps(metrics["splits"], indent=2))
    print(f"Saved models to {args.out}")
    print(f"Saved reports to {args.reports}")


if __name__ == "__main__":
    main()
