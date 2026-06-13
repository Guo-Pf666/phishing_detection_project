from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)


def main():
    # UCI Phishing Websites Dataset, id=327
    phishing_websites = fetch_ucirepo(id=327)

    X = phishing_websites.data.features.copy()
    y = phishing_websites.data.targets.copy()

    # y 通常是单列 DataFrame，转成 Series 方便处理
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]

    print("=" * 60)
    print("数据集基本信息")
    print("=" * 60)
    print("特征矩阵 X shape:", X.shape)
    print("标签 y shape:", y.shape)

    print("\n前 5 行特征：")
    print(X.head())

    print("\n标签分布：")
    print(y.value_counts())

    print("\n缺失值总数：")
    print(X.isna().sum().sum())

    print("\n特征名：")
    for i, col in enumerate(X.columns, start=1):
        print(f"{i:02d}. {col}")

    print("\n每个特征的取值数量：")
    print(X.nunique().sort_values())

    # 保存一份 CSV，后续不用每次联网获取
    df = X.copy()
    df["target_raw"] = y.values
    output_path = DATA_DIR / "phishing_websites_uci327.csv"
    df.to_csv(output_path, index=False)

    print("\n已保存到：", output_path)


if __name__ == "__main__":
    main()