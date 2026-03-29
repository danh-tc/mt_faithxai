"""
GradCAM, GradCAM++, và Gradient Attention Rollout cho MTFaithXAI (Swin-T backbone).

Tất cả hàm nhận vào model + image và trả về heatmap [H, W] đã normalize về [0, 1].
"""
import torch
import torch.nn.functional as F
import numpy as np
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def _swin_reshape_transform(tensor):
    """Chuyển Swin-T activation về [B, C, H, W] cho pytorch-grad-cam.
    timm SwinTransformerBlock.norm2 output là [B, N, C] (sequence format).
    """
    if tensor.ndim == 3:
        # [B, N, C] → [B, C, H, W]
        B, N, C = tensor.shape
        side = int(N ** 0.5)
        return tensor.reshape(B, side, side, C).permute(0, 3, 1, 2).contiguous()
    # [B, H, W, C] → [B, C, H, W]
    return tensor.permute(0, 3, 1, 2).contiguous()


def _get_target_layer(model):
    """Trả về layer cuối cùng của encoder để làm target cho GradCAM."""
    # timm swin_tiny features_only: FeatureListNet dùng layers_3 (stage 4), output [B, 7, 7, 768]
    return model.encoder.model.layers_3.blocks[-1].norm2


class GradCAMWrapper:
    """Wrapper để MTFaithXAI hoạt động với pytorch-grad-cam (chỉ trả về logits)."""
    def __init__(self, model):
        self.model = model

    def __call__(self, x):
        logits, _ = self.model(x)
        return logits

    # Expose attributes pytorch-grad-cam cần
    def __getattr__(self, name):
        return getattr(self.model, name)

    def named_modules(self):
        return self.model.named_modules()

    def parameters(self):
        return self.model.parameters()

    def eval(self):
        self.model.eval()
        return self

    def train(self, mode=True):
        self.model.train(mode)
        return self


def compute_gradcam(model, image, target_class=None, device='cpu'):
    """
    Args:
        model:        MTFaithXAI (eval mode)
        image:        [3, H, W] tensor
        target_class: int hoặc None (dùng predicted class)
        device:       'cpu' hoặc 'cuda'
    Returns:
        heatmap: [H, W] numpy array, values in [0, 1]
    """
    model.eval()
    wrapper      = GradCAMWrapper(model)
    target_layer = _get_target_layer(model)

    cam = GradCAM(
        model=wrapper,
        target_layers=[target_layer],
        reshape_transform=_swin_reshape_transform,
    )

    input_tensor = image.unsqueeze(0).to(device)
    targets      = [ClassifierOutputTarget(target_class)] if target_class is not None else None
    heatmap      = cam(input_tensor=input_tensor, targets=targets)  # [1, H, W]
    return heatmap[0]   # [H, W]


def compute_gradcam_plus(model, image, target_class=None, device='cpu'):
    """GradCAM++ — giống GradCAM nhưng dùng GradCAMPlusPlus."""
    model.eval()
    wrapper      = GradCAMWrapper(model)
    target_layer = _get_target_layer(model)

    cam = GradCAMPlusPlus(
        model=wrapper,
        target_layers=[target_layer],
        reshape_transform=_swin_reshape_transform,
    )

    input_tensor = image.unsqueeze(0).to(device)
    targets      = [ClassifierOutputTarget(target_class)] if target_class is not None else None
    heatmap      = cam(input_tensor=input_tensor, targets=targets)
    return heatmap[0]


def compute_attention_rollout(model, image, device='cpu'):
    """
    Gradient Attention Rollout cho Swin-T.
    Tích lũy attention weights qua tất cả transformer blocks,
    upsample về kích thước ảnh gốc.

    Returns:
        heatmap: [H, W] numpy array, values in [0, 1]
    """
    model.eval()
    H, W      = image.shape[-2], image.shape[-1]
    img_t     = image.unsqueeze(0).to(device)

    attn_maps = []

    def _hook(module, input, output):
        # Swin attn output: (x, attn_weights) — attn_weights [B, num_heads, N, N]
        if isinstance(output, tuple) and len(output) == 2:
            attn_maps.append(output[1].detach().cpu())

    hooks = []
    for module in model.encoder.model.modules():
        # Register hook on WindowAttention blocks
        cls_name = type(module).__name__
        if 'WindowAttention' in cls_name:
            hooks.append(module.register_forward_hook(_hook))

    with torch.no_grad():
        model(img_t)

    for h in hooks:
        h.remove()

    if not attn_maps:
        # Fallback: return uniform heatmap nếu hooks không capture được
        heatmap = np.ones((H, W), dtype=np.float32) / (H * W)
        return heatmap

    # Rollout: tích lũy attention qua các blocks
    # attn_maps[i]: [B, num_heads, N, N] — average over heads
    result = None
    for attn in attn_maps:
        # attn: [B, num_heads, N, N] → mean over heads → [B, N, N]
        attn_avg = attn.mean(dim=1)   # [B, N, N]
        attn_avg = attn_avg + torch.eye(attn_avg.shape[-1]).unsqueeze(0)
        attn_avg = attn_avg / attn_avg.sum(dim=-1, keepdim=True)
        if result is None:
            result = attn_avg
        else:
            # Matmul nếu cùng kích thước N, skip nếu khác (different stages)
            if result.shape == attn_avg.shape:
                result = torch.bmm(attn_avg, result)

    # result: [1, N, N] → lấy attention từ [CLS] token (row 0) hoặc mean
    attn_vec = result[0].mean(dim=0)   # [N]
    side     = int(attn_vec.shape[0] ** 0.5)
    if side * side != attn_vec.shape[0]:
        side = int(attn_vec.shape[0] ** 0.5) + 1
        attn_vec = attn_vec[:side * side]

    attn_2d  = attn_vec.reshape(1, 1, side, side)
    heatmap  = F.interpolate(attn_2d.float(), size=(H, W),
                             mode='bilinear', align_corners=False)
    heatmap  = heatmap.squeeze().numpy()

    # Normalize [0, 1]
    hmin, hmax = heatmap.min(), heatmap.max()
    if hmax - hmin > 1e-8:
        heatmap = (heatmap - hmin) / (hmax - hmin)
    return heatmap
