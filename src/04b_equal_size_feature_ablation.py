from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer, f1_score, recall_score, precision_score

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression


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


def main():
    X, y = load_data()
    models = get_models()

    min_group_size = min(len(cols) for cols in FEATURE_GROUPS.values())
    print(f"统一抽取特征数量：{min_group_size}")

    n_repeats = 30
    rng = np.random.default_rng(42)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scoring = {
        "macro_f1": "f1_macro",
        "precision_phishing": make_scorer(precision_score, pos_label=1),
        "recall_phishing": make_scorer(recall_score, pos_label=1),
        "f1_phishing": make_scorer(f1_score, pos_label=1),
    }

    rows = []

    for repeat in range(n_repeats):
        print(f"\n重复实验 {repeat + 1}/{n_repeats}")

        for group_name, cols in FEATURE_GROUPS.items():
            sampled_cols = rng.choice(cols, size=min_group_size, replace=False).tolist()
            X_sub = X[sampled_cols]

            for model_name, model in models.items():
                print(f"特征组：{group_name:16s} | 模型：{model_name:18s} | repeat={repeat + 1}")

                scores = cross_validate(
                    model,
                    X_sub,
                    y,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=-1
                )

                row = {
                    "repeat": repeat + 1,
                    "feature_group": group_name,
                    "n_features": min_group_size,
                    "sampled_features": ",".join(sampled_cols),
                    "model": model_name,
                }

                for metric in scoring.keys():
                    values = scores[f"test_{metric}"]
                    row[f"{metric}_mean"] = np.mean(values)
                    row[f"{metric}_std"] = np.std(values)

                rows.append(row)

    detailed_results = pd.DataFrame(rows)

    detailed_path = TABLE_DIR / "equal_size_feature_ablation_detailed.csv"
    detailed_results.to_csv(detailed_path, index=False)

    summary = (
        detailed_results
        .groupby(["feature_group", "model", "n_features"], as_index=False)
        .agg(
            macro_f1_mean=("macro_f1_mean", "mean"),
            macro_f1_std_across_repeats=("macro_f1_mean", "std"),
            recall_phishing_mean=("recall_phishing_mean", "mean"),
            recall_phishing_std_across_repeats=("recall_phishing_mean", "std"),
            precision_phishing_mean=("precision_phishing_mean", "mean"),
            precision_phishing_std_across_repeats=("precision_phishing_mean", "std"),
            f1_phishing_mean=("f1_phishing_mean", "mean"),
            f1_phishing_std_across_repeats=("f1_phishing_mean", "std"),
        )
    )

    summary = summary.sort_values(
        by=["macro_f1_mean", "recall_phishing_mean"],
        ascending=False
    )

    summary_path = TABLE_DIR / "equal_size_feature_ablation_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n等特征数量控制实验汇总：")
    print(summary.round(4))

    print("\n详细结果已保存：", detailed_path)
    print("汇总结果已保存：", summary_path)


if __name__ == "__main__":
    main()