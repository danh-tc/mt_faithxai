import argparse
import os
import random
from collections import defaultdict
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from data.busi_dataset import BUSIDataset
from data.busbra_dataset import BUSBRADataset
from data.busuclm_dataset import BUSUCLMDataset
from models.mt_faithxai import MTFaithXAI
from xai.gradcam_methods import (
    compute_attention_rollout,
    compute_gradcam,
    compute_gradcam_plus,
)
from xai.insertion_deletion_auc import compute_insertion_deletion_auc
from xai.metrics import compute_dice, compute_epg, compute_iou, compute_pointing_game
from xai.shap_gradient import compute_shap_gradient


ALL_METHODS = ["ours", "gradcam", "gradcam++", "shap", "attn_rollout"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--config_name", type=str, default="unknown")
    parser.add_argument(
        "--dataset", type=str, default="busi", choices=["busi", "busbra", "busuclm"]
    )
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument(
        "--busuclm_mode", type=str, default="eval_xai", choices=["eval_xai", "eval_all"]
    )
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--background_size", type=int, default=8)
    parser.add_argument("--insdel_steps", type=int, default=50)
    parser.add_argument(
        "--methods",
        type=str,
        default="ours,gradcam,gradcam++,shap,attn_rollout",
        help="Comma-separated subset of: ours,gradcam,gradcam++,shap,attn_rollout",
    )
    parser.add_argument("--output_csv", type=str, default="results/xai_metrics.csv")
    return parser.parse_args()


def resolve_device(arg: str) -> torch.device:
    if arg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_cfg(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


SPLIT_SEED = 42  # Fixed regardless of training seed — ensures all runs (seed 42/123/456) evaluate on the same test split.


def build_dataset(cfg: Dict, args):
    if args.dataset == "busi":
        return BUSIDataset(
            root=cfg["data"]["busi_root"],
            mode=args.split,
            image_size=cfg["data"].get("image_size", 224),
            seed=SPLIT_SEED,
        )
    if args.dataset == "busbra":
        return BUSBRADataset(root=cfg["data"]["busbra_root"])
    return BUSUCLMDataset(root=cfg["data"]["busuclm_root"], mode=args.busuclm_mode)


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


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    heatmap = heatmap.astype(np.float32)
    hmin, hmax = float(np.min(heatmap)), float(np.max(heatmap))
    if hmax - hmin < 1e-8:
        return np.zeros_like(heatmap, dtype=np.float32)
    return (heatmap - hmin) / (hmax - hmin)


def prepare_background(dataset, count: int) -> torch.Tensor:
    if count <= 0:
        count = 1
    count = min(count, len(dataset))
    imgs = []
    for idx in range(count):
        img, _, _ = dataset[idx]
        imgs.append(img)
    return torch.stack(imgs, dim=0)


def get_subset_if_needed(dataset, max_samples: int, seed: int):
    if max_samples <= 0 or max_samples >= len(dataset):
        return dataset
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=max_samples, replace=False).tolist()
    return Subset(dataset, indices)


def parse_methods(text: str) -> List[str]:
    methods = [m.strip() for m in text.split(",") if m.strip()]
    invalid = [m for m in methods if m not in ALL_METHODS]
    if invalid:
        raise ValueError(f"Unsupported methods: {invalid}. Supported: {ALL_METHODS}")
    return methods


def main():
    args = parse_args()
    set_seed(args.seed)
    cfg = load_cfg(args.config)
    device = resolve_device(args.device)
    methods = parse_methods(args.methods)

    dataset = build_dataset(cfg, args)
    dataset = get_subset_if_needed(dataset, args.max_samples, args.seed)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)

    model = load_model(cfg, args.checkpoint, device)
    bg_source = dataset.dataset if isinstance(dataset, Subset) else dataset
    background = prepare_background(bg_source, args.background_size)

    metric_buf = {
        m: defaultdict(list)
        for m in methods
    }

    for images, masks, _ in loader:
        image = images[0]
        gt_mask = masks[0].float().cpu()
        image_device = image.to(device)

        with torch.no_grad():
            logits, seg_map = model(image_device.unsqueeze(0))
            pred_cls = int(logits.argmax(dim=1).item())
            ours_map = seg_map.squeeze().detach().cpu()

        for method in methods:
            if method == "ours":
                heatmap_t = ours_map.float()
            elif method == "gradcam":
                heatmap_t = torch.from_numpy(
                    compute_gradcam(model, image, target_class=pred_cls, device=device.type)
                )
            elif method == "gradcam++":
                heatmap_t = torch.from_numpy(
                    compute_gradcam_plus(model, image, target_class=pred_cls, device=device.type)
                )
            elif method == "attn_rollout":
                heatmap_t = torch.from_numpy(
                    compute_attention_rollout(model, image, device=device.type)
                )
            else:
                heatmap_t = torch.from_numpy(
                    compute_shap_gradient(
                        model=model,
                        image=image,
                        background=background,
                        target_class=pred_cls,
                        device=device.type,
                    )
                )

            heatmap_t = torch.from_numpy(normalize_heatmap(heatmap_t.numpy()))

            pg = compute_pointing_game(heatmap_t, gt_mask)
            epg = compute_epg(heatmap_t, gt_mask)
            ins_auc, del_auc = compute_insertion_deletion_auc(
                model=model,
                image=image,
                heatmap=heatmap_t.to(device),
                n_steps=args.insdel_steps,
                device=device.type,
            )
            ins_del = float(ins_auc - del_auc)

            metric_buf[method]["pg"].append(float(pg))
            metric_buf[method]["epg"].append(float(epg))
            metric_buf[method]["ins_del_auc"].append(ins_del)

            # Keep Dice/IoU as canonical only for Ours; other methods are left NaN.
            if method == "ours":
                metric_buf[method]["dice"].append(float(compute_dice(heatmap_t, gt_mask)))
                metric_buf[method]["iou"].append(float(compute_iou(heatmap_t, gt_mask)))
            else:
                metric_buf[method]["dice"].append(np.nan)
                metric_buf[method]["iou"].append(np.nan)

    rows = []
    for method in methods:
        rows.append(
            {
                "config_name": args.config_name,
                "seed": int(args.seed),
                "dataset": args.dataset,
                "split": args.split if args.dataset == "busi" else "",
                "busuclm_mode": args.busuclm_mode if args.dataset == "busuclm" else "",
                "method": method,
                "num_samples": int(len(metric_buf[method]["pg"])),
                "dice": float(np.nanmean(metric_buf[method]["dice"])),
                "iou": float(np.nanmean(metric_buf[method]["iou"])),
                "pg": float(np.nanmean(metric_buf[method]["pg"])),
                "epg": float(np.nanmean(metric_buf[method]["epg"])),
                "ins_del_auc": float(np.nanmean(metric_buf[method]["ins_del_auc"])),
                "checkpoint": args.checkpoint or "",
            }
        )

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    out_df = pd.DataFrame(rows)
    if os.path.exists(args.output_csv):
        prev = pd.read_csv(args.output_csv)
        out_df = pd.concat([prev, out_df], ignore_index=True)
    out_df.to_csv(args.output_csv, index=False)

    print("XAI evaluation done.")
    print(f"dataset={args.dataset}, methods={methods}, samples={len(dataset)}")
    print(f"Saved metrics -> {args.output_csv}")


if __name__ == "__main__":
    main()
