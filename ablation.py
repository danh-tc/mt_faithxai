import argparse
import os

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--classification_csv",
        type=str,
        default="results/classification_metrics.csv",
    )
    parser.add_argument("--xai_csv", type=str, default="results/xai_metrics.csv")
    parser.add_argument("--dataset", type=str, default="busi")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--xai_method", type=str, default="ours")
    parser.add_argument(
        "--output_table1", type=str, default="results/ablation_table1_abc.csv"
    )
    parser.add_argument(
        "--output_table2", type=str, default="results/ablation_table2_lambda.csv"
    )
    return parser.parse_args()


def ensure_csv(path: str, name: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} not found: {path}")


def filter_scope(df: pd.DataFrame, dataset: str, split: str) -> pd.DataFrame:
    out = df[df["dataset"] == dataset].copy()
    if "split" in out.columns and split:
        out = out[(out["split"] == split) | (out["split"] == "")]
    return out


def build_table1(cls_df: pd.DataFrame, xai_df: pd.DataFrame, method: str) -> pd.DataFrame:
    configs = ["config_a", "config_b", "config_c_0.5_0.5"]
    cls_use = cls_df[cls_df["config_name"].isin(configs)].copy()
    xai_use = xai_df[
        (xai_df["config_name"].isin(configs)) & (xai_df["method"] == method)
    ].copy()

    cls_cols = [
        "config_name",
        "accuracy",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "auc_weighted_ovr",
        "specificity_weighted",
    ]
    xai_cols = ["config_name", "dice", "iou", "pg", "epg", "ins_del_auc"]
    cls_use = cls_use[cls_cols].groupby("config_name", as_index=False).mean(numeric_only=True)
    xai_use = xai_use[xai_cols].groupby("config_name", as_index=False).mean(numeric_only=True)

    out = cls_use.merge(xai_use, on="config_name", how="left")
    order = pd.Categorical(out["config_name"], categories=configs, ordered=True)
    out = out.sort_values(by="config_name", key=lambda s: order)
    return out


def build_table2(cls_df: pd.DataFrame, xai_df: pd.DataFrame, method: str) -> pd.DataFrame:
    configs = [
        "config_c_0.3_0.3",
        "config_c_0.5_0.5",
        "config_c_0.7_0.3",
        "config_c_0.3_0.7",
    ]
    cls_use = cls_df[cls_df["config_name"].isin(configs)].copy()
    xai_use = xai_df[
        (xai_df["config_name"].isin(configs)) & (xai_df["method"] == method)
    ].copy()

    cls_cols = [
        "config_name",
        "accuracy",
        "f1_weighted",
        "auc_weighted_ovr",
        "specificity_weighted",
    ]
    xai_cols = ["config_name", "dice", "iou", "pg", "epg", "ins_del_auc"]
    cls_use = cls_use[cls_cols].groupby("config_name", as_index=False).mean(numeric_only=True)
    xai_use = xai_use[xai_cols].groupby("config_name", as_index=False).mean(numeric_only=True)

    out = cls_use.merge(xai_use, on="config_name", how="left")
    order = pd.Categorical(out["config_name"], categories=configs, ordered=True)
    out = out.sort_values(by="config_name", key=lambda s: order)
    return out


def main():
    args = parse_args()
    ensure_csv(args.classification_csv, "classification csv")
    ensure_csv(args.xai_csv, "xai csv")

    cls_df = pd.read_csv(args.classification_csv)
    xai_df = pd.read_csv(args.xai_csv)

    cls_df = filter_scope(cls_df, dataset=args.dataset, split=args.split)
    xai_df = filter_scope(xai_df, dataset=args.dataset, split=args.split)

    table1 = build_table1(cls_df, xai_df, method=args.xai_method)
    table2 = build_table2(cls_df, xai_df, method=args.xai_method)

    os.makedirs(os.path.dirname(args.output_table1) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.output_table2) or ".", exist_ok=True)
    table1.to_csv(args.output_table1, index=False)
    table2.to_csv(args.output_table2, index=False)

    print("Ablation tables generated.")
    print(f"Table 1 -> {args.output_table1}")
    print(f"Table 2 -> {args.output_table2}")


if __name__ == "__main__":
    main()
