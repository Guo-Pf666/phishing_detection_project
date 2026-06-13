from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score


warnings.filterwarnings("ignore")


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    dataset = fetch_ucirepo(id=327)
    X = dataset.data.features.copy()
    y_raw = dataset.data.targets.copy()

    if isinstance(y_raw, pd.DataFrame):
        y_raw = y_raw.iloc[:, 0]

    unique_values = sorted(pd.Series(y_raw).unique().tolist())

    if set(unique_values) == {-1, 1}:
        y = (y_raw == -1).astype(int)
    elif set(unique_values) == {0, 1}:
        y = y_raw.astype(int)
    else:
        raise ValueError(f"未知标签编码：{unique_values}")

    return X, pd.Series(y, name="is_phishing")


def main():
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=3000, random_state=42))
    ])

    model.fit(X_train, y_train)

    # phishing 的预测概率
    y_prob = model.predict_proba(X_test)[:, 1]

    thresholds = np.arange(0.10, 0.91, 0.05)
    rows = []

    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)

        rows.append({
            "threshold": threshold,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision_phishing": precision_score(y_test, y_pred, pos_label=1),
            "recall_phishing": recall_score(y_test, y_pred, pos_label=1),
            "f1_phishing": f1_score(y_test, y_pred, pos_label=1),
            "macro_f1": f1_score(y_test, y_pred, average="macro"),
        })

    results = pd.DataFrame(rows)

    output_csv = TABLE_DIR / "threshold_analysis_results.csv"
    results.to_csv(output_csv, index=False)

    print("\n阈值分析结果：")
    print(results.round(4))
    print("\n已保存：", output_csv)

    # 画阈值变化曲线
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(results["threshold"], results["precision_phishing"], marker="o", label="Precision")
    ax.plot(results["threshold"], results["recall_phishing"], marker="o", label="Recall")
    ax.plot(results["threshold"], results["f1_phishing"], marker="o", label="F1")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold Analysis for Phishing Detection")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    output_fig = FIGURE_DIR / "threshold_analysis_curve.png"
    plt.savefig(output_fig, dpi=300)
    plt.close()

    print("阈值曲线已保存：", output_fig)


if __name__ == "__main__":
    main()