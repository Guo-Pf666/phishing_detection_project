from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score

from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.svm import SVC


warnings.filterwarnings("ignore")


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "results" / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)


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


def get_models():
    return {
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

        "DecisionTree": DecisionTreeClassifier(random_state=42),

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),

        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10, gamma="scale", random_state=42))
        ]),

        "AdaBoost": AdaBoostClassifier(
            n_estimators=200,
            learning_rate=0.5,
            random_state=42
        ),

        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }


def main():
    X, y = load_data()
    models = get_models()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "precision_phishing": make_scorer(precision_score, pos_label=1),
        "recall_phishing": make_scorer(recall_score, pos_label=1),
        "f1_phishing": make_scorer(f1_score, pos_label=1),
    }

    rows = []

    for name, model in models.items():
        print(f"正在交叉验证：{name}")

        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        row = {"model": name}

        for metric in scoring.keys():
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = np.mean(values)
            row[f"{metric}_std"] = np.std(values)

        rows.append(row)

    results = pd.DataFrame(rows)
    results = results.sort_values(by="macro_f1_mean", ascending=False)

    print("\n5 折交叉验证结果：")
    print(results.round(4))

    output_path = TABLE_DIR / "cross_validation_results.csv"
    results.to_csv(output_path, index=False)
    print("\n已保存：", output_path)


if __name__ == "__main__":
    main()