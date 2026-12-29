"""
Classical ML sentiment-analysis pipeline
Based on the ML portion visible in the supplied notebook screenshots.

Expected CSV columns: review, sentiment
Sentiment values may be positive/negative (or 1/0).
Run:
    python code1_ml_sentiment.py --data IMDB_Dataset.csv
Optional:
    python code1_ml_sentiment.py --data reviews.csv --review-col text --label-col sentiment
"""

import argparse
import os
import re
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC


SEED = 42


def clean_text(text):
    """Basic text cleaning; TF-IDF handles tokenization and stop words."""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_dataset(path, review_col, label_col):
    df = pd.read_csv(path)
    missing = {review_col, label_col} - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns {sorted(missing)}. Available columns: {list(df.columns)}"
        )
    df = df[[review_col, label_col]].dropna().copy()
    df[review_col] = df[review_col].map(clean_text)

    def encode_label(value):
        value = str(value).strip().lower()
        if value in {"positive", "pos", "1", "1.0"}:
            return 1
        if value in {"negative", "neg", "0", "0.0"}:
            return 0
        raise ValueError(
            f"Unrecognized sentiment label {value!r}; use positive/negative or 1/0."
        )

    df[label_col] = df[label_col].map(encode_label)
    return df[review_col], df[label_col]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to the reviews CSV file")
    parser.add_argument("--review-col", default="review")
    parser.add_argument("--label-col", default="sentiment")
    parser.add_argument("--output", default="ml_results")
    args = parser.parse_args()

    output = Path(args.output)
    models_dir = output / "saved_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(args.data, args.review_col, args.label_col)
    print("Dataset shape:", (len(X), 2))
    print("Missing values after cleaning:", X.isna().sum() + y.isna().sum())
    print("Sentiment distribution:")
    print(y.map({0: "negative", 1: "positive"}).value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    # TF-IDF feature extraction, as in the supplied notebook.
    tfidf = TfidfVectorizer(
        max_features=10000, ngram_range=(1, 2),
        min_df=2, max_df=0.95, sublinear_tf=True
    )
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)
    joblib.dump(tfidf, models_dir / "tfidf_vectorizer.joblib")
    print("TF-IDF training shape:", X_train_vec.shape)
    print("TF-IDF testing shape:", X_test_vec.shape)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=SEED
        ),
        "Naive Bayes": MultinomialNB(),
        "SVM": LinearSVC(class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=None, n_jobs=-1,
            class_weight="balanced_subsample", random_state=SEED
        ),
    }

    rows, scores, predictions = [], {}, {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train_vec, y_train)
        train_seconds = time.perf_counter() - start

        start = time.perf_counter()
        pred = model.predict(X_test_vec)
        infer_seconds = time.perf_counter() - start

        # SVM decision_function is a valid ranking score for ROC-AUC.
        if hasattr(model, "predict_proba"):
            score = model.predict_proba(X_test_vec)[:, 1]
        else:
            score = model.decision_function(X_test_vec)

        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "Specificity": tn / (tn + fp) if (tn + fp) else 0,
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, score),
            "Training_seconds": train_seconds,
            "Inference_seconds": infer_seconds,
        }
        rows.append(row)
        scores[name], predictions[name] = score, pred
        joblib.dump(model, models_dir / (name.lower().replace(" ", "_") + ".joblib"))
        print(f"\n{name}")
        print(pd.Series(row).to_string())
        print(classification_report(
            y_test, pred, target_names=["Negative", "Positive"], zero_division=0
        ))

    results = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    results.to_csv(output / "ml_metrics.csv", index=False)
    print("\nModel comparison:")
    print(results.to_string(index=False))

    # Accuracy/metric comparison.
    metric_cols = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "ROC_AUC"]
    results.set_index("Model")[metric_cols].plot(
        kind="bar", figsize=(13, 6), ylim=(0, 1.05)
    )
    plt.title("Classical ML Sentiment Model Comparison")
    plt.ylabel("Score")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output / "ml_metrics_comparison.png", dpi=160)
    plt.close()

    # Confusion matrices.
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, name in zip(axes.flat, models):
        sns.heatmap(
            confusion_matrix(y_test, predictions[name]), annot=True,
            fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"], ax=ax
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output / "ml_confusion_matrices.png", dpi=160)
    plt.close()

    # ROC curves.
    plt.figure(figsize=(8, 6))
    for name, score in scores.items():
        fpr, tpr, _ = roc_curve(y_test, score)
        auc = roc_auc_score(y_test, score)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Classical ML Models")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "ml_roc_curves.png", dpi=160)
    plt.close()

    best_name = results.iloc[0]["Model"]
    print(f"\nBest model by test accuracy: {best_name}")
    print(f"Results and saved models are in: {output.resolve()}")


if __name__ == "__main__":
    main()
