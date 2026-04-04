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
    Gradient Attention Rollout cho Swin-T (Chefer et al., 2021).

    Ref: Chefer et al., "Transformer Interpretability Beyond Attention Visualization",
    CVPR 2021. Weights attention maps by gradients → fixes corner bias của pure rollout.

    Cơ chế:
    1. Forward pass: capture attention weights qua attn_drop hook
    2. Backward pass: capture gradients tại cùng attention weights
    3. Weight attention bởi gradient (chỉ giữ positive contributions)
    4. Rollout qua Stage 4 blocks với residual connection

    Returns:
        heatmap: [H, W] numpy array, values in [0, 1]
    """
    model.eval()
    H, W  = image.shape[-2], image.shape[-1]
    img_t = image.unsqueeze(0).to(device)
    img_t.requires_grad_(False)

    attn_maps = []   # attention weights per block
    attn_grads = []  # gradients w.r.t. attention weights

    # Hook captures attention weights AND registers grad hook
    def _fwd_hook(module, input, output):
        if len(input) > 0 and isinstance(input[0], torch.Tensor):
            attn = input[0]
            attn_maps.append(attn)
            # Register backward hook on this tensor to capture gradient
            attn.register_hook(lambda grad: attn_grads.append(grad.detach().cpu()))

    hooks = []
    for name, module in model.encoder.model.named_modules():
        if 'attn_drop' in name:
            hooks.append(module.register_forward_hook(_fwd_hook))

    # Forward pass WITH gradient
    logits, _ = model(img_t)
    pred_class = logits.argmax(dim=1).item()

    # Backward pass — compute gradient of pred_class score w.r.t. attn weights
    model.zero_grad()
    logits[0, pred_class].backward()

    for h in hooks:
        h.remove()

    if not attn_maps or not attn_grads:
        # Fallback: uniform heatmap
        return np.ones((H, W), dtype=np.float32) / (H * W)

    # Gradients captured in reverse order — reverse to match forward order
    attn_grads_ordered = attn_grads[::-1]

    # Stage 4: blocks với num_windows=1 (7×7 global attention)
    stage4_attn  = [a.detach().cpu() for a in attn_maps  if a.shape[0] == 1]
    stage4_grads = [g               for g in attn_grads_ordered if g.shape[0] == 1]

    if not stage4_attn:
        stage4_attn  = [attn_maps[-1].detach().cpu()]
        stage4_grads = [attn_grads_ordered[-1]]

    n = min(len(stage4_attn), len(stage4_grads))
    stage4_attn  = stage4_attn[:n]
    stage4_grads = stage4_grads[:n]

    # Gradient Attention Rollout
    result = None
    for attn, grad in zip(stage4_attn, stage4_grads):
        # attn, grad: [1, heads, N, N]
        # Weight attention by gradient, keep only positive (Chefer et al.)
        weighted = (attn * grad.clamp(min=0)).mean(dim=1)   # [1, N, N]

        # Residual connection
        eye = torch.eye(weighted.shape[-1]).unsqueeze(0)
        weighted = weighted + eye
        weighted = weighted / weighted.sum(dim=-1, keepdim=True)

        result = weighted if result is None else torch.bmm(weighted, result)

    # Aggregate: mean over query tokens → [N] → reshape 7×7
    attn_vec = result[0].mean(dim=0)
    side     = int(round(attn_vec.shape[0] ** 0.5))

    attn_2d = attn_vec[:side * side].reshape(1, 1, side, side)
    heatmap = F.interpolate(attn_2d.float(), size=(H, W),
                            mode='bilinear', align_corners=False)
    heatmap = heatmap.squeeze().numpy()

    hmin, hmax = heatmap.min(), heatmap.max()
    if hmax - hmin > 1e-8:
        heatmap = (heatmap - hmin) / (hmax - hmin)
    return heatmap
