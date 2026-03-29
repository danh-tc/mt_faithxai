import torch


def compute_dice(pred_map, gt_mask, threshold=0.5):
    """pred_map: [H,W] float, gt_mask: [H,W] binary"""
    pred_bin = (pred_map > threshold).float()
    inter = (pred_bin * gt_mask).sum()
    return (2 * inter / (pred_bin.sum() + gt_mask.sum() + 1e-6)).item()


def compute_iou(pred_map, gt_mask, threshold=0.5):
    pred_bin = (pred_map > threshold).float()
    inter = (pred_bin * gt_mask).sum()
    union = pred_bin.sum() + gt_mask.sum() - inter
    return (inter / (union + 1e-6)).item()


def compute_pointing_game(heatmap, gt_mask):
    """PG: max activation của heatmap có nằm trong GT mask không."""
    flat_idx = heatmap.argmax()
    h = flat_idx // heatmap.shape[1]
    w = flat_idx %  heatmap.shape[1]
    return float(gt_mask[h, w] > 0.5)


def compute_epg(heatmap, gt_mask):
    """EPG: tỉ lệ energy của heatmap nằm trong GT mask."""
    energy_in  = (heatmap * (gt_mask > 0.5).float()).sum()
    energy_all = heatmap.sum() + 1e-6
    return (energy_in / energy_all).item()
