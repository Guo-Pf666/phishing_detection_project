from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer, f1_score, recall_score, precision_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


warnings.filterwarnings("ignore")


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "results" / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)


FEATURE_GROUPS = {
    "address_bar": [
        "having_ip_address",
        "url_length",
        "shortining_service",
        "having_at_symbol",
        "double_slash_redirecting",
        "prefix_suffix",
        "having_sub_domain",
        "sslfinal_state",
        "domain_registration_length",
        "favicon",
        "port",
        "https_token",
    ],

    "abnormal": [
        "request_url",
        "url_of_anchor",
        "links_in_tags",
        "sfh",
        "submitting_to_email",
        "abnormal_url",
    ],

    "html_javascript": [
        "redirect",
        "on_mouseover",
        "rightclick",
        "popupwindow",
        "iframe",
    ],

    "domain": [
        "age_of_domain",
        "dnsrecord",
        "web_traffic",
        "page_rank",
        "google_index",
        "links_pointing_to_page",
        "statistical_report",
    ],
}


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
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, random_state=42))
        ]),

        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10, gamma="scale", random_state=42))
        ]),

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),
    }


def validate_feature_groups(X):
    """
    检查分组里的特征名是否都存在。
    如果某个名字不一致，会打印出来。
    """
    all_columns = set(X.columns)

    for group_name, cols in FEATURE_GROUPS.items():
        missing = [c for c in cols if c not in all_columns]
        if missing:
            print(f"警告：特征组 {group_name} 中有不存在的特征：{missing}")

    grouped = []
    for cols in FEATURE_GROUPS.values():
        grouped.extend(cols)

    missing_from_groups = [c for c in X.columns if c not in grouped]
    if missing_from_groups:
        print("\n没有被纳入分组的特征：")
        print(missing_from_groups)


def main():
    X, y = load_data()
    validate_feature_groups(X)

    models = get_models()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scoring = {
        "macro_f1": "f1_macro",
        "recall_phishing": make_scorer(recall_score, pos_label=1),
        "precision_phishing": make_scorer(precision_score, pos_label=1),
        "f1_phishing": make_scorer(f1_score, pos_label=1),
    }

    experiment_groups = dict(FEATURE_GROUPS)
    experiment_groups["all_features"] = list(X.columns)

    rows = []

    for group_name, cols in experiment_groups.items():
        # 防止因为列名大小写或版本差异导致报错
        cols = [c for c in cols if c in X.columns]
        X_sub = X[cols]

        for model_name, model in models.items():
            print(f"特征组：{group_name:16s} | 模型：{model_name}")

            scores = cross_validate(
                model,
                X_sub,
                y,
                cv=cv,
                scoring=scoring,
                n_jobs=-1
            )

            row = {
                "feature_group": group_name,
                "n_features": len(cols),
                "model": model_name,
            }

            for metric in scoring.keys():
                values = scores[f"test_{metric}"]
                row[f"{metric}_mean"] = np.mean(values)
                row[f"{metric}_std"] = np.std(values)

            rows.append(row)

    results = pd.DataFrame(rows)
    results = results.sort_values(
        by=["macro_f1_mean", "recall_phishing_mean"],
        ascending=False
    )

    print("\n特征贡献实验结果：")
    print(results.round(4))

    output_path = TABLE_DIR / "feature_ablation_results.csv"
    results.to_csv(output_path, index=False)
    print("\n已保存：", output_path)


if __name__ == "__main__":
    main()