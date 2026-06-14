from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score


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


def build_experiment_groups(X):
    all_features = list(X.columns)

    experiments = {
        "all_features": all_features
    }

    for group_name, group_cols in FEATURE_GROUPS.items():
        remaining_cols = [col for col in all_features if col not in group_cols]
        experiments[f"remove_{group_name}"] = remaining_cols

    return experiments


def main():
    X, y = load_data()
    models = get_models()
    experiments = build_experiment_groups(X)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scoring = {
        "macro_f1": "f1_macro",
        "precision_phishing": make_scorer(precision_score, pos_label=1),
        "recall_phishing": make_scorer(recall_score, pos_label=1),
        "f1_phishing": make_scorer(f1_score, pos_label=1),
    }

    rows = []

    for exp_name, cols in experiments.items():
        X_sub = X[cols]

        for model_name, model in models.items():
            print(f"实验：{exp_name:24s} | 特征数：{len(cols):2d} | 模型：{model_name}")

            scores = cross_validate(
                model,
                X_sub,
                y,
                cv=cv,
                scoring=scoring,
                n_jobs=-1
            )

            row = {
                "experiment": exp_name,
                "n_features": len(cols),
                "model": model_name,
            }

            for metric in scoring.keys():
                values = scores[f"test_{metric}"]
                row[f"{metric}_mean"] = np.mean(values)
                row[f"{metric}_std"] = np.std(values)

            rows.append(row)

    results = pd.DataFrame(rows)

    # 计算相对 all_features 的性能下降
    baseline = (
        results[results["experiment"] == "all_features"]
        [["model", "macro_f1_mean", "recall_phishing_mean", "f1_phishing_mean"]]
        .rename(columns={
            "macro_f1_mean": "baseline_macro_f1",
            "recall_phishing_mean": "baseline_recall_phishing",
            "f1_phishing_mean": "baseline_f1_phishing",
        })
    )

    results = results.merge(baseline, on="model", how="left")

    results["macro_f1_drop"] = results["baseline_macro_f1"] - results["macro_f1_mean"]
    results["recall_phishing_drop"] = results["baseline_recall_phishing"] - results["recall_phishing_mean"]
    results["f1_phishing_drop"] = results["baseline_f1_phishing"] - results["f1_phishing_mean"]

    results = results.sort_values(
        by=["model", "macro_f1_drop"],
        ascending=[True, False]
    )

    output_path = TABLE_DIR / "leave_one_group_out_results.csv"
    results.to_csv(output_path, index=False)

    print("\n去除特征组实验结果：")
    print(results.round(4))

    print("\n已保存：", output_path)


if __name__ == "__main__":
    main()