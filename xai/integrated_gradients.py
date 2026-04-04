"""
Integrated Gradients cho MTFaithXAI.

Ref: Sundararajan et al., "Axiomatic Attribution for Deep Networks", ICML 2017.
Satisfies completeness + sensitivity axioms — stronger theoretical guarantees than GradCAM.
"""
import torch
import numpy as np


def compute_integrated_gradients(model, image, target_class=None,
                                  n_steps=50, device='cpu'):
    """
    Tính Integrated Gradients heatmap.

    Args:
        model:        MTFaithXAI (eval mode)
        image:        [3, H, W] tensor
        target_class: int hoặc None (dùng predicted class)
        n_steps:      số interpolation steps (50 là đủ)
        device:       'cpu' hoặc 'cuda'
    Returns:
        heatmap: [H, W] numpy array, values in [0, 1]
    """
    model.eval()
    img = image.to(device)
    baseline = torch.zeros_like(img)  # black image baseline

    with torch.no_grad():
        logits, _ = model(img.unsqueeze(0))
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

    # Interpolate baseline → image: [n_steps, 3, H, W]
    alphas = torch.linspace(0, 1, n_steps, device=device)
    interpolated = baseline.unsqueeze(0) + alphas.view(n_steps, 1, 1, 1) * (img - baseline).unsqueeze(0)
    interpolated.requires_grad_(True)

    # Single batched forward pass
    logits_batch, _ = model(interpolated)          # [n_steps, num_classes]
    target_scores = logits_batch[:, target_class]  # [n_steps]
    target_scores.sum().backward()

    # Gradients: [n_steps, 3, H, W]
    grads = interpolated.grad.detach()             # [n_steps, 3, H, W]

    # Riemann trapezoidal approximation of integral
    avg_grads = grads.mean(dim=0)                  # [3, H, W]
    integrated = avg_grads * (img - baseline)      # [3, H, W]

    # Aggregate channels → [H, W]
    heatmap = integrated.abs().mean(dim=0).cpu().numpy()

    hmin, hmax = heatmap.min(), heatmap.max()
    if hmax - hmin > 1e-8:
        heatmap = (heatmap - hmin) / (hmax - hmin)
    return heatmap.astype(np.float32)
