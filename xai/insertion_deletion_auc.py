import torch
import numpy as np
import torchvision.transforms.functional as TF


def compute_insertion_deletion_auc(model, image, heatmap,
                                   n_steps=50, device='cpu'):
    """
    Tính Insertion AUC và Deletion AUC.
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
    heatmap_flat = heatmap.reshape(-1)
    sorted_idx   = torch.argsort(heatmap_flat, descending=True)

    # Baseline: Gaussian blurred image cho insertion
    baseline = TF.gaussian_blur(image.cpu(), kernel_size=51).to(device)
    img_t    = image.to(device)

    steps = np.linspace(0, 1, n_steps)
    insertion_scores, deletion_scores = [], []

    with torch.no_grad():
        logits, _ = model(img_t.unsqueeze(0))
        pred_class = logits.argmax(dim=1).item()

        for frac in steps:
            n_mask = int(frac * n_pixels)
            mask   = torch.zeros(n_pixels, device=device)
            if n_mask > 0:
                mask[sorted_idx[:n_mask]] = 1.0
            mask = mask.reshape(1, 1, H, W).expand(1, image.shape[0], H, W)

            # Insertion: thêm dần pixels từ blurred → original
            ins_img = baseline.unsqueeze(0) * (1 - mask) + img_t.unsqueeze(0) * mask
            ins_logits, _ = model(ins_img)
            ins_scores_val = torch.softmax(ins_logits, dim=1)[0, pred_class].item()
            insertion_scores.append(ins_scores_val)

            # Deletion: xóa dần pixels từ original → blurred
            del_img = img_t.unsqueeze(0) * (1 - mask) + baseline.unsqueeze(0) * mask
            del_logits, _ = model(del_img)
            del_scores_val = torch.softmax(del_logits, dim=1)[0, pred_class].item()
            deletion_scores.append(del_scores_val)

    ins_auc = float(np.trapz(insertion_scores, steps))
    del_auc = float(np.trapz(deletion_scores, steps))
    return ins_auc, del_auc
