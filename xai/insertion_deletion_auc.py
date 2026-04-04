import torch
import numpy as np
import torchvision.transforms.functional as TF


def compute_insertion_deletion_auc(model, image, heatmap,
                                   n_steps=50, device='cpu'):
    """
    Tính Insertion AUC và Deletion AUC — batched version (50x faster).
    Citation: Petsiuk et al., RISE, BMVC 2018.

    Args:
        model:   MTFaithXAI model (eval mode)
        image:   [3, H, W] tensor
        heatmap: [H, W] float tensor (values >= 0)
        n_steps: số bước pixel removal/insertion
        device:  'cpu' hoặc 'cuda'
    Returns:
        (insertion_auc, deletion_auc)
    """
    model.eval()
    H, W     = image.shape[-2], image.shape[-1]
    n_pixels = H * W

    # Flatten heatmap → sort pixels từ cao đến thấp
    heatmap_flat = heatmap.reshape(-1).to(device)
    sorted_idx   = torch.argsort(heatmap_flat, descending=True)

    # Baseline: Gaussian blurred image cho insertion
    baseline = TF.gaussian_blur(image.cpu(), kernel_size=51).to(device)
    img_t    = image.to(device)

    steps = np.linspace(0, 1, n_steps)
    n_pixels_per_step = [int(f * n_pixels) for f in steps]

    # Pre-build tất cả masks dạng batch [n_steps, 1, H, W]
    masks = torch.zeros(n_steps, n_pixels, device=device)
    for i, n_mask in enumerate(n_pixels_per_step):
        if n_mask > 0:
            masks[i, sorted_idx[:n_mask]] = 1.0
    masks = masks.reshape(n_steps, 1, H, W)          # [S, 1, H, W]

    # Build batched insertion/deletion images [n_steps, 3, H, W]
    ins_imgs = baseline.unsqueeze(0) * (1 - masks) + img_t.unsqueeze(0) * masks
    del_imgs = img_t.unsqueeze(0) * (1 - masks) + baseline.unsqueeze(0) * masks

    with torch.no_grad():
        # Get pred_class from original image
        logits, _ = model(img_t.unsqueeze(0))
        pred_class = logits.argmax(dim=1).item()

        # Single batched forward pass for insertion and deletion
        ins_logits, _ = model(ins_imgs)   # [n_steps, num_classes]
        del_logits, _ = model(del_imgs)   # [n_steps, num_classes]

    insertion_scores = torch.softmax(ins_logits, dim=1)[:, pred_class].cpu().numpy()
    deletion_scores  = torch.softmax(del_logits, dim=1)[:, pred_class].cpu().numpy()

    trapz = getattr(np, 'trapezoid', None) or np.trapz
    ins_auc = float(trapz(insertion_scores, steps))
    del_auc = float(trapz(deletion_scores, steps))
    return ins_auc, del_auc
