import argparse
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')  # headless server — no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from data.busi_dataset import BUSIDataset
from data.busbra_dataset import BUSBRADataset
from data.busuclm_dataset import BUSUCLMDataset
from models.mt_faithxai import MTFaithXAI


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument(
        "--dataset", type=str, default="busi", choices=["busi", "busbra", "busuclm"]
    )
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument(
        "--busuclm_mode", type=str, default="eval_all", choices=["eval_all", "eval_xai"]
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--config_name", type=str, default="unknown")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output_csv", type=str, default="results/classification_metrics.csv"
    )
    parser.add_argument(
        "--cm_png", type=str, default="results/confusion_matrix.png"
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_cfg(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_dataset(cfg: Dict, args) -> Tuple[torch.utils.data.Dataset, List[str]]:
    if args.dataset == "busi":
        ds = BUSIDataset(
            root=cfg["data"]["busi_root"],
            mode=args.split,
            image_size=cfg["data"].get("image_size", 224),
        )
        names = ["benign", "malignant", "normal"]
    elif args.dataset == "busbra":
        ds = BUSBRADataset(root=cfg["data"]["busbra_root"],
                           image_size=cfg["data"].get("image_size", 224))
        names = ["benign", "malignant"]
    else:
        ds = BUSUCLMDataset(root=cfg["data"]["busuclm_root"], mode=args.busuclm_mode,
                            image_size=cfg["data"].get("image_size", 224))
        names = ["benign", "malign", "normal"]
    return ds, names


def load_model(cfg: Dict, checkpoint: str, device: torch.device) -> MTFaithXAI:
    model = MTFaithXAI(
        num_classes=cfg["model"]["num_classes"],
        pretrained=False,
        use_attention_gate=cfg["model"].get("use_attention_gate", True),
        use_decoder=cfg["model"].get("use_decoder", True),
    ).to(device)
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location=device)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state, strict=False)
    model.eval()
    return model


def collect_predictions(model, loader, device: torch.device, num_pred_classes: int = 3):
    """
    num_pred_classes: số classes dùng khi predict.
    BUS-BRA = 2 (mask normal head — Plan decision #3 Option A).
    BUSI / BUS-UCLM = 3.
    """
    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for images, _, labels in loader:
            images = images.to(device)
            logits, _ = model(images)
            logits = logits[:, :num_pred_classes]   # mask normal head for BUS-BRA
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())
            y_prob.extend(probs.cpu().numpy().tolist())
    return np.array(y_true), np.array(y_pred), np.array(y_prob)


def compute_specificity(cm: np.ndarray) -> Tuple[float, float]:
    supports = cm.sum(axis=1).astype(float)
    per_class = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        denom = tn + fp
        per_class.append(float(tn / denom) if denom > 0 else 0.0)

    macro = float(np.mean(per_class))
    weighted = float(np.average(per_class, weights=supports)) if supports.sum() > 0 else 0.0
    return macro, weighted


def safe_auc(y_true: np.ndarray, y_prob: np.ndarray, n_classes: int) -> Tuple[float, float]:
    try:
        if n_classes <= 2:
            # Binary case: use positive class probability.
            y_pos = y_prob[:, 1] if y_prob.shape[1] > 1 else y_prob[:, 0]
            auc = roc_auc_score(y_true, y_pos)
            return float(auc), float(auc)
        macro = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        weighted = roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
        return float(macro), float(weighted)
    except Exception:
        return float("nan"), float("nan")


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], save_path: str):
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)

    threshold = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            plt.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color)

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    args = parse_args()
    cfg = load_cfg(args.config)
    device = resolve_device(args.device)

    print(f"Loading dataset ({args.dataset}/{args.split})...")
    dataset, class_names = build_dataset(cfg, args)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )
    print(f"Dataset: {len(dataset)} samples")

    print(f"Loading checkpoint: {args.checkpoint}")
    model = load_model(cfg, args.checkpoint, device)
    print("Running inference...")
    # BUS-BRA: 2 classes (benign/malignant) → mask normal head (Plan decision #3 Option A)
    num_pred_classes = 2 if args.dataset == "busbra" else 3
    y_true, y_pred, y_prob = collect_predictions(model, loader, device, num_pred_classes)

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)

    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    spec_macro, spec_weighted = compute_specificity(cm)
    auc_macro, auc_weighted = safe_auc(y_true, y_prob, n_classes=len(class_names))

    row = {
        "config_name": args.config_name,
        "seed": int(args.seed),
        "dataset": args.dataset,
        "split": args.split if args.dataset == "busi" else "",
        "busuclm_mode": args.busuclm_mode if args.dataset == "busuclm" else "",
        "num_samples": int(len(y_true)),
        "accuracy": float(acc),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "specificity_macro": float(spec_macro),
        "specificity_weighted": float(spec_weighted),
        "auc_macro_ovr": float(auc_macro),
        "auc_weighted_ovr": float(auc_weighted),
        "checkpoint": args.checkpoint or "",
    }

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    out_df = pd.DataFrame([row])
    if os.path.exists(args.output_csv):
        prev = pd.read_csv(args.output_csv)
        out_df = pd.concat([prev, out_df], ignore_index=True)
    out_df.to_csv(args.output_csv, index=False)

    plot_confusion_matrix(cm, class_names=class_names, save_path=args.cm_png)

    print("Evaluation done.")
    print(f"dataset={args.dataset}, samples={len(y_true)}, acc={acc:.4f}, f1w={f1_weighted:.4f}")
    print(f"Saved metrics -> {args.output_csv}")
    print(f"Saved confusion matrix -> {args.cm_png}")


if __name__ == "__main__":
    main()
