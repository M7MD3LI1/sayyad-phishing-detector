"""Training, persistence and prediction for the phishing URL model.

Dataset: PhiUSIIL Phishing URL Dataset (UCI Machine Learning
Repository, id 967), downloaded at training time into ``data/`` (which
is gitignored). Only the raw ``URL`` column and ``label`` are used --
the dataset also ships page-content features, but those cannot be
computed for a URL a user pastes in without fetching the page, so using
them would create train/serve skew. Label 1 = legitimate, 0 = phishing
in the source file; internally the positive class is phishing (= 1).
"""

from __future__ import annotations

import io
import json
import pickle
import zipfile
from pathlib import Path

from .explain import explain, rules_score, verdict
from .features import FEATURE_NAMES, MODEL_FEATURES, extract_features, model_feature_vector

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
METRICS_PATH = ROOT / "metrics.json"

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/967/"
    "phiusiil+phishing+url+dataset.zip"
)
DATASET_CSV = "PhiUSIIL_Phishing_URL_Dataset.csv"


class ModelNotTrainedError(RuntimeError):
    """Raised when a prediction needs the model but no artifact exists."""


def download_dataset(data_dir: Path = DATA_DIR) -> Path:
    """Download and unpack the PhiUSIIL CSV into ``data_dir`` (cached)."""
    import requests

    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / DATASET_CSV
    if csv_path.exists() and csv_path.stat().st_size > 1_000_000:
        return csv_path
    print(f"Downloading dataset from {DATASET_URL} ...")
    response = requests.get(DATASET_URL, timeout=120)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        archive.extract(DATASET_CSV, data_dir)
    return csv_path


def load_dataset(csv_path: Path):
    """Return (urls, labels) with labels flipped so 1 = phishing."""
    import pandas as pd

    frame = pd.read_csv(csv_path, usecols=["URL", "label"], encoding="utf-8-sig")
    frame = frame.dropna(subset=["URL"]).drop_duplicates(subset=["URL"])
    urls = frame["URL"].astype(str).tolist()
    labels = (1 - frame["label"].astype(int)).tolist()  # 1 = phishing
    return urls, labels


def _metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_pred = [1 if p >= threshold else 0 for p in y_prob]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _artifact_stats(urls, labels) -> dict:
    """Collection-artifact rates per class, recorded with the metrics."""
    def rates(selected):
        n = len(selected) or 1
        return {
            "https_rate": round(sum(u.startswith("https://") for u in selected) / n, 4),
            "www_rate": round(sum("://www." in u for u in selected) / n, 4),
            "has_path_rate": round(
                sum(len(u.split("://", 1)[-1].split("/", 1)[-1]) > 0
                    and "/" in u.split("://", 1)[-1] for u in selected) / n, 4),
        }
    return {
        "legitimate": rates([u for u, y in zip(urls, labels) if y == 0]),
        "phishing": rates([u for u, y in zip(urls, labels) if y == 1]),
    }


def train(csv_path: Path | None = None, seed: int = 42) -> dict:
    """Train RandomForest + logistic-regression baseline; save artifacts.

    Writes ``artifacts/model.pkl`` (gitignored) and ``metrics.json`` at
    the repository root, and returns the metrics dict.
    """
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if csv_path is None:
        csv_path = download_dataset()
    urls, labels = load_dataset(csv_path)
    print(f"Loaded {len(urls)} unique URLs "
          f"({sum(labels)} phishing, {len(labels) - sum(labels)} legitimate)")

    print("Extracting lexical features ...")
    X = np.array([model_feature_vector(u) for u in urls], dtype=float)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    print(f"Train {len(y_train)} / test {len(y_test)} (stratified, seed {seed})")

    print("Training logistic regression baseline ...")
    baseline = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)
    )
    baseline.fit(X_train, y_train)
    baseline_metrics = _metrics(y_test, baseline.predict_proba(X_test)[:, 1])

    print("Training random forest ...")
    forest = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=seed,
    )
    forest.fit(X_train, y_train)
    forest_metrics = _metrics(y_test, forest.predict_proba(X_test)[:, 1])

    importances = sorted(
        zip(MODEL_FEATURES, forest.feature_importances_),
        key=lambda pair: pair[1],
        reverse=True,
    )

    metrics = {
        "dataset": {
            "name": "PhiUSIIL Phishing URL Dataset",
            "source": "UCI Machine Learning Repository (id 967)",
            "url": "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset",
            "license": "CC BY 4.0",
            "rows_after_dedup": len(urls),
            "phishing": int(sum(labels)),
            "legitimate": int(len(labels) - sum(labels)),
            "columns_used": ["URL", "label"],
        },
        "split": {"test_size": 0.20, "stratified": True, "seed": seed,
                  "train_rows": int(len(y_train)), "test_rows": int(len(y_test))},
        "features_extracted": FEATURE_NAMES,
        "model_features": MODEL_FEATURES,
        "artifact_features_excluded": (
            "Scheme, www. prefix, path and query features are excluded "
            "from the model: in PhiUSIIL every legitimate URL is an "
            "https://www.<domain> homepage with no path, so those "
            "features encode dataset collection, not phishing. See "
            "MODEL_FEATURES in sayyad/features.py."
        ),
        "dataset_artifacts": _artifact_stats(urls, labels),
        "models": {
            "random_forest": {
                "params": {"n_estimators": 200, "min_samples_leaf": 2},
                **forest_metrics,
            },
            "logistic_regression": {"params": {"max_iter": 1000}, **baseline_metrics},
        },
        "feature_importances": [
            {"feature": name, "importance": round(float(value), 4)}
            for name, value in importances
        ],
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as handle:
        pickle.dump({"model": forest, "features": MODEL_FEATURES}, handle)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")
    return metrics


def load_model(path: Path = MODEL_PATH):
    if not Path(path).exists():
        raise ModelNotTrainedError(
            f"No trained model at {path}. Run `python scripts/train.py` first "
            "(it downloads the dataset and trains), or use the rules-only "
            "fallback explicitly."
        )
    with open(path, "rb") as handle:
        return pickle.load(handle)["model"]


def predict(url: str, model=None, allow_rules_fallback: bool = True) -> dict:
    """Classify one URL. Returns verdict, probability, reasons and mode."""
    features = extract_features(url)
    mode = "model"
    if model is None:
        try:
            model = load_model()
        except ModelNotTrainedError:
            if not allow_rules_fallback:
                raise
            mode = "rules-only"
    if mode == "model":
        vector = [model_feature_vector(url)]
        probability = float(model.predict_proba(vector)[0][1])
    else:
        probability = rules_score(features)
    result = {
        "url": url,
        "verdict": verdict(probability),
        "probability": round(probability, 4),
        "mode": mode,
        "reasons": explain(url, features),
        "features": features,
    }
    if mode == "rules-only":
        result["warning"] = (
            "No trained model found; this score comes from the documented "
            "rules-only fallback. Run `python scripts/train.py` to train."
        )
    return result
