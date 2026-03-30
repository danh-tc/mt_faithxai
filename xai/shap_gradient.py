"""
SHAP GradientExplainer cho MTFaithXAI.

Dùng shap.GradientExplainer (KHÔNG phải DeepExplainer) — hoạt động với Swin-T.
Ref: plan v10.0, R3 risk note: GradientExplainer chậm (~45s/image) nhưng đúng.
"""
import torch
import numpy as np
import shap


class _ClassificationWrapper(torch.nn.Module):
    """Wrap MTFaithXAI để chỉ trả về logits — SHAP không biết về seg_map."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        logits, _ = self.model(x)
        return logits


def compute_shap_gradient(model, image, background, target_class=None, device='cpu'):
    """
    Tính SHAP heatmap bằng GradientExplainer.

    Args:
        model:        MTFaithXAI (eval mode)
        image:        [3, H, W] tensor
        background:   [N, 3, H, W] tensor — background samples (N=5..20)
        target_class: int hoặc None (dùng predicted class)
        device:       'cpu' hoặc 'cuda'
    Returns:
        heatmap: [H, W] numpy array, values in [0, 1]
    """
    model.eval()
    wrapper = _ClassificationWrapper(model).to(device)
    wrapper.eval()

    bg   = background.to(device)
    img  = image.unsqueeze(0).to(device)

    if target_class is None:
        with torch.no_grad():
            logits, _ = model(img)
        target_class = int(logits.argmax(dim=1).item())

    explainer   = shap.GradientExplainer(wrapper, bg)
    shap_values = explainer.shap_values(img)

    # shap 0.45: ndarray (batch, C, H, W, num_classes)
    # shap <0.42: list of (batch, C, H, W) per class
    sv = np.array(shap_values)
    if sv.ndim == 5:
        # (1, C, H, W, num_classes) → pick target class → (C, H, W)
        sv = sv[0, :, :, :, target_class]
    elif sv.ndim == 4:
        # (num_classes, batch, C*H*W) or similar — fallback: mean over classes
        sv = sv[target_class]
        if sv.ndim == 2:                   # (batch, C*H*W)
            H = W = int(sv.shape[-1] ** 0.5)
            sv = sv[0].reshape(1, H, W)    # treat as 1-channel
        else:
            sv = sv[0]                     # (C, H, W)
    else:
        sv = sv.squeeze(0) if sv.shape[0] == 1 else sv[target_class]

    # Aggregate over channels: absolute mean → [H, W]
    heatmap = np.abs(sv).mean(axis=0)

    # Normalize [0, 1]
    hmin, hmax = heatmap.min(), heatmap.max()
    if hmax - hmin > 1e-8:
        heatmap = (heatmap - hmin) / (hmax - hmin)
    return heatmap.astype(np.float32)
