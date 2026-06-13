from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay,
)

from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.svm import SVC


warnings.filterwarnings("ignore")


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results"
TABLE_DIR = RESULT_DIR / "tables"
FIGURE_DIR = RESULT_DIR / "figures"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """
    加载 UCI Phishing Websites 数据集。
    通常该数据集标签编码为：
    -1: phishing
     1: legitimate

    为了让评价指标更符合安全场景，这里统一设置：
    phishing = 1
    legitimate = 0
    """
    dataset = fetch_ucirepo(id=327)

    X = dataset.data.features.copy()
    y_raw = dataset.data.targets.copy()

    if isinstance(y_raw, pd.DataFrame):
        y_raw = y_raw.iloc[:, 0]

    unique_values = sorted(pd.Series(y_raw).unique().tolist())
    print("原始标签取值：", unique_values)
    print("原始标签分布：")
    print(pd.Series(y_raw).value_counts())

    # 常见 UCI 编码：-1 表示 phishing，1 表示 legitimate
    if set(unique_values) == {-1, 1}:
        y = (y_raw == -1).astype(int)
    elif set(unique_values) == {0, 1}:
        # 如果已经是 0/1，这里默认 1 是 phishing
        y = y_raw.astype(int)
    else:
        raise ValueError(f"未知标签编码：{unique_values}，请先检查 target 含义。")

    print("\n转换后标签分布：0=legitimate, 1=phishing")
    print(pd.Series(y).value_counts())

    return X, pd.Series(y, name="is_phishing")


def get_models():
    """
    传统统计学习模型集合。
    其中 Logistic、LDA、KNN、SVM 对特征尺度更敏感，所以放入 StandardScaler。
    """
    models = {
        "GaussianNB": GaussianNB(),

        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, random_state=42))
        ]),

        "LDA": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearDiscriminantAnalysis())
        ]),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=7))
        ]),

        "DecisionTree": DecisionTreeClassifier(
            random_state=42,
            max_depth=None
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),

        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                kernel="rbf",
                C=10,
                gamma="scale",
                probability=True,
                random_state=42
            ))
        ]),

        "AdaBoost": AdaBoostClassifier(
            n_estimators=200,
            learning_rate=0.5,
            random_state=42
        ),

        "GradientBoosting": GradientBoostingClassifier(
            random_state=42
        ),
    }

    return models


def get_score_for_auc(model, X_test):
    """
    ROC-AUC 需要连续分数。
    优先使用 predict_proba，其次使用 decision_function。
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)[:, 1]

    if hasattr(model, "decision_function"):
        return model.decision_function(X_test)

    # Pipeline 情况
    if hasattr(model, "named_steps"):
        clf = model.named_steps["clf"]
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X_test)[:, 1]
        if hasattr(model, "decision_function"):
            return model.decision_function(X_test)

    return None


def evaluate_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = get_models()
    results = []
    fitted_models = {}

    for name, model in models.items():
        print(f"\n正在训练模型：{name}")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        y_score = get_score_for_auc(model, X_test)

        if y_score is not None:
            auc = roc_auc_score(y_test, y_score)
        else:
            auc = np.nan

        row = {
            "model": name,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision_phishing": precision_score(y_test, y_pred, pos_label=1),
            "recall_phishing": recall_score(y_test, y_pred, pos_label=1),
            "f1_phishing": f1_score(y_test, y_pred, pos_label=1),
            "macro_f1": f1_score(y_test, y_pred, average="macro"),
            "roc_auc": auc,
        }

        results.append(row)
        fitted_models[name] = model

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="macro_f1", ascending=False)

    return results_df, fitted_models, X_test, y_test


def save_best_confusion_matrix(results_df, fitted_models, X_test, y_test):
    best_model_name = results_df.iloc[0]["model"]
    best_model = fitted_models[best_model_name]

    print("\n" + "=" * 60)
    print("最优模型：", best_model_name)
    print("=" * 60)

    y_pred = best_model.predict(X_test)

    print("\n分类报告：")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["legitimate", "phishing"],
        digits=4
    ))

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["legitimate", "phishing"],
        ax=ax
    )
    ax.set_title(f"Confusion Matrix - {best_model_name}")
    plt.tight_layout()

    output_path = FIGURE_DIR / "best_model_confusion_matrix.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print("混淆矩阵已保存：", output_path)


def main():
    X, y = load_data()

    results_df, fitted_models, X_test, y_test = evaluate_models(X, y)

    print("\n" + "=" * 60)
    print("模型对比结果")
    print("=" * 60)
    print(results_df.round(4))

    output_csv = TABLE_DIR / "model_comparison_results.csv"
    results_df.to_csv(output_csv, index=False)
    print("\n结果表已保存：", output_csv)

    save_best_confusion_matrix(results_df, fitted_models, X_test, y_test)


if __name__ == "__main__":
    main()