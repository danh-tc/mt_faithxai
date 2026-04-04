import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(pred, target, eps=1e-6):
    """pred, target: [B, 1, H, W] hoặc [B, H, W]"""
    pred   = pred.view(pred.size(0), -1)
    target = target.view(target.size(0), -1)
    inter  = (pred * target).sum(dim=1)
    return 1 - (2 * inter + eps) / (pred.sum(dim=1) + target.sum(dim=1) + eps)


class ConditionalLoss(nn.Module):
    """
    Conditional segmentation loss (Option C):
      - benign/malignant: λ1*Dice + λ2*BCE với GT mask
      - normal:           λ2*BCE với zero mask (dạy decoder "im lặng")
    """
    def __init__(self, lambda1=0.5, lambda2=0.5,
                 class_weights=None, num_classes=3):
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        weights = torch.tensor(class_weights) if class_weights else None
        self.cls_criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

    def forward(self, logits, seg_map, labels, masks):
        """
        logits:  [B, num_classes]
        seg_map: [B, 1, H, W]
        labels:  [B]  — 0=benign, 1=malignant, 2=normal
        masks:   [B, H, W]  — GT mask (zeros cho normal)
        """
        L_cls = self.cls_criterion(logits, labels)

        seg_map = seg_map.squeeze(1).float()  # [B, H, W] — cast to fp32 (safe with BF16 autocast)
        masks   = masks.float()

        is_normal = (labels == 2)       # bool mask [B]

        L_seg = torch.zeros(len(labels), device=logits.device)

        # benign / malignant: Dice + BCE
        # F.binary_cross_entropy requires fp32 and must run outside autocast
        with torch.amp.autocast('cuda', enabled=False):
            if (~is_normal).any():
                idx = ~is_normal
                d = dice_loss(seg_map[idx].unsqueeze(1), masks[idx].unsqueeze(1))
                b = F.binary_cross_entropy(seg_map[idx], masks[idx],
                                           reduction='none').mean(dim=(-2, -1))
                L_seg[idx] = self.lambda1 * d + self.lambda2 * b

            # normal: BCE với zero mask
            if is_normal.any():
                idx  = is_normal
                zero = torch.zeros_like(masks[idx])
                b    = F.binary_cross_entropy(seg_map[idx], zero,
                                              reduction='none').mean(dim=(-2, -1))
                L_seg[idx] = self.lambda2 * b

        return L_cls + L_seg.mean()
