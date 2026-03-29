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

    explainer   = shap.GradientExplainer(wrapper, bg)
    shap_values = explainer.shap_values(img)
    # shap_values: list of [1, 3, H, W] per class, hoặc [num_classes, 1, 3, H, W]

    if target_class is None:
        with torch.no_grad():
            logits, _ = model(img)
        target_class = logits.argmax(dim=1).item()

    # Lấy SHAP values cho target class
    # shap_values là list (per class) hoặc ndarray [num_classes, 1, 3, H, W]
    sv = shap_values[target_class]   # [1, 3, H, W]

    sv = np.array(sv).squeeze(0)         # [3, H, W]

    # Aggregate over channels: absolute mean
    heatmap = np.abs(sv).mean(axis=0)    # [H, W]

    # Normalize [0, 1]
    hmin, hmax = heatmap.min(), heatmap.max()
    if hmax - hmin > 1e-8:
        heatmap = (heatmap - hmin) / (hmax - hmin)
    return heatmap.astype(np.float32)
