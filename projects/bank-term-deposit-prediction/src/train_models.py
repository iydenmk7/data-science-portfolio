"""Run four bank term-deposit classification experiments.

Usage: python src/train_models.py --data data/bank-additional-full.csv
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
ECONOMIC_FEATURES = [
    "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"
]


def build_model(X, algorithm):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])
    if algorithm == "logistic":
        estimator = LogisticRegression(max_iter=2000, random_state=42)
    elif algorithm == "tree":
        estimator = DecisionTreeClassifier(max_depth=5, random_state=42)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def save_chart(results, path):
    names = ["Logistic\nBase", "Logistic\nFull", "Tree\nBase", "Tree\nFull"]
    x = np.arange(4)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax, metrics, maximum in [
        (axes[0], ("Accuracy", "Precision"), 1.05),
        (axes[1], ("Recall", "F1"), 0.45)
    ]:
        for i, metric in enumerate(metrics):
            bars = ax.bar(x + (i - .5) * .35, results[metric], .35, label=metric)
            for bar in bars:
                ax.annotate(f"{bar.get_height():.3f}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(x, names)
        ax.set_ylim(0, maximum)
        ax.set_ylabel("Score")
        ax.set_title(" vs. ".join(metrics))
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Bank term deposit: held-out model performance", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
        default=ROOT / "data" / "bank-additional-full.csv")
    args = parser.parse_args()
    if not args.data.exists():
        raise FileNotFoundError(
            f"Dataset not found: {args.data}. Download bank-additional-full.csv "
            "from https://archive.ics.uci.edu/dataset/222/bank+marketing"
        )

    df = pd.read_csv(args.data, sep=";")
    y = (df["y"] == "yes").astype(int)
    X_full = df.drop(columns=["y", "duration"])
    X_base = X_full.drop(columns=ECONOMIC_FEATURES)

    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=.2, random_state=42, stratify=y
    )
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    experiments = [
        ("Logistic (Base)", X_base, "logistic"),
        ("Logistic (Full)", X_full, "logistic"),
        ("Tree (Base)", X_base, "tree"),
        ("Tree (Full)", X_full, "tree"),
    ]
    rows, matrices = [], []
    for name, X, algorithm in experiments:
        model = build_model(X.iloc[train_idx], algorithm)
        model.fit(X.iloc[train_idx], y_train)
        predictions = model.predict(X.iloc[test_idx])
        tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1": f1_score(y_test, predictions, zero_division=0)
        })
        matrices.append({"Model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp})
        if algorithm == "tree":
            print(f"{name}: depth={model.named_steps['model'].get_depth()}, "
                  f"leaves={model.named_steps['model'].get_n_leaves()}")

    results = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    results.to_csv(ROOT / "results" / "model_results.csv", index=False)
    pd.DataFrame(matrices).to_csv(ROOT / "results" / "confusion_matrices.csv", index=False)
    save_chart(results, ROOT / "figures" / "model_comparison.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    y.value_counts().sort_index().rename(index={0: "No", 1: "Yes"}).plot.bar(ax=ax)
    ax.set_title("Term deposit subscriptions")
    ax.set_ylabel("Number of observations")
    ax.set_xlabel("Subscribed")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "subscription_distribution.png", dpi=220)
    plt.close(fig)
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
