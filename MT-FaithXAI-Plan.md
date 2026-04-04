# Research Plan v11.0 — MT-FaithXAI
## Infrastructure: Local (Windows CPU) → RunPod 1× RTX 4000 Ada (20 GB VRAM)

> **Status:** ✅ v12.0 — Tách biệt rõ workflow local (test) và RunPod (train thật)
> **Thay đổi chính từ v11.0:**
> - **Workflow 2 giai đoạn**: Local (CPU, test pipeline) → RunPod (GPU, train thật)
> - **Data local**: `C:\Users\DANH Tran Cong\Desktop\workspace\data\` (ngoài repo, không download)
> - **Data trên pod**: download từ Google Drive vào `/workspace/data/` qua `setup.sh`
> - `DEFAULT_ROOT` trong cả 3 dataset class trỏ đúng path local mới
> - `fast_dev_run` vẫn dùng FakeDataset (không cần data thật), nhưng verify script dùng data local thật
> - Mọi quyết định từ v11.0 giữ nguyên

---

## 0. TẤT CẢ QUYẾT ĐỊNH ĐÃ CHỐT ✅

| # | Vấn đề | Quyết định v10.0 |
|---|---|---|
| 1 | Dataset | BUSI (train/test) + BUS-BRA + BUS-UCLM (cross-dataset eval) |
| 2 | Normal class | **Option C** — BCE only, zero mask, không Dice |
| 3 | BUS-BRA mismatch | **Option A** — bỏ normal head khi test |
| 4 | BUS-UCLM eval scope | **Chỉ 264 ảnh có lesion** (174 benign + 90 malignant); bỏ 419 normal |
| 5 | Backbone | **Swin-T** chính, EfficientNet-B4 baseline |
| 6 | Hardware | RunPod RTX 4000 Ada (20 GB), bf16 |
| 7 | XAI methods | **5 methods**: GradCAM, GradCAM++, SHAP (GradientExplainer), Attention Rollout, Ours |
| 8 | XAI faithfulness metrics | **5 metrics**: Dice, IoU, PG, EPG, **Insertion-Deletion AUC** |
| 9 | Mask binarization | 0.5 fixed |
| 10 | Experiment tracking | Wandb free tier |
| 11 | Model name | **MT-FaithXAI** |
| 12 | Paper framing | **Benchmark-centric + Empirical Finding** |
| 13 | Journal priority | BSPC #1 → CIBM #2 → ESWA #3 |
| 14 | Submit target | **Fast Track: ~Tuần 10, tháng 6/2026** |

---

## 1. COMPETITIVE LANDSCAPE (Cập nhật 2026-03-29)

### 1.1 Trạng thái HyFormer-Net — Tin tốt

HyFormer-Net (arXiv 2511.01013) nộp tháng 11/2025. Tính đến 2026-03-29 **vẫn chỉ là preprint, chưa có version v2 nào** — nghĩa là sau ~5 tháng chưa được accept ở journal. Cửa sổ thời gian còn mở, nhưng không nên chủ quan.

**⚠️ Rủi ro mới phát hiện trong v10.0:** HyFormer-Net đã tự nhận *"first cross-dataset generalization study for hybrid CNN-Transformers in breast ultrasound"* với kết quả zero-shot transfer thất bại (Dice: 0.058) nhưng fine-tuning 10% target data phục hồi 92.5% performance. Đây là claim về **performance generalization (Dice)**, không phải **XAI faithfulness generalization** — hai câu hỏi khoa học hoàn toàn khác. Contribution #4 của mình vẫn nguyên vẹn nhưng cần differentiate rõ ràng hơn.

### 1.2 Landscape đầy đủ (tháng 3/2026)

| Paper | Venue / Status | Multi-task? | XAI? | Quant. XAI? | Cross-dataset XAI? |
|---|---|---|---|---|---|
| **HyFormer-Net** (Nov 2025) | arXiv preprint (5 tháng chưa accept) | ✅ | ✅ IoU only | ❌ 1 metric/1 method | ❌ Dice only |
| **CMPB Dec 2024** | ✅ Published Q1 | ✅ | ❌ | ❌ | ❌ |
| **MedIA Jan 2025** | ✅ Published Q1 | ✅ | ❌ | ❌ | ❌ |
| **MTL-OCA** (Frontiers Oncol, Apr 2025) | ✅ Published | ✅ | ❌ | ❌ | ❌ |
| **Sci. Reports 2025 XAI eval** | ✅ Published | ❌ | ✅ 6 methods | ✅ 5 metrics (model-agnostic) | ❌ Natural images |
| **"Seeing Isn't Always Believing"** (arXiv Jan 2026) | arXiv preprint | ❌ | ✅ GradCAM | ✅ Perturbation-based | ❌ Lung CT only |
| **MT-FaithXAI (Ours)** | — | ✅ | ✅ | **✅ 5 metrics, 5 methods** | **✅ BUSI→BUS-BRA, BUS-UCLM** |

### 1.3 Gap "vàng" vẫn còn — không paper nào làm đủ 4 điều sau:

```
✅ 1. Multi-task Swin-T với segmentation supervision
✅ 2. Benchmark ≥4 XAI methods với GT-mask-based faithfulness metrics
✅ 3. Empirical proof: "supervision, not architecture = key ingredient" (A/B/C ablation)
✅ 4. Cross-dataset XAI faithfulness validation (BUSI → BUS-BRA, BUS-UCLM)
```

### 1.4 Related Work sentences — cập nhật v10.0

**Về HyFormer-Net (cập nhật để phân biệt cross-dataset claim):**
> *"Concurrently, HyFormer-Net [Z] introduces a dual-branch CNN-Transformer for joint segmentation and classification, and conducts cross-dataset transfer experiments measuring segmentation Dice under domain shift. Our work addresses a fundamentally different question: whether explanation faithfulness — not diagnostic performance — generalizes across datasets. We further benchmark five XAI methods across five GT-mask-based metrics and provide a three-configuration ablation demonstrating that segmentation supervision, not multi-task architecture, is the critical driver of faithful explanations — none of which HyFormer-Net addresses."*

**Về MTL-OCA (Frontiers Oncol, Apr 2025) — paper mới cần cite:**
> *"Lu et al. [W] proposed MTL-OCA, a multi-task framework with object contextual attention for joint segmentation and classification on OASBUD and UDIAT datasets. Like other multi-task approaches, this work does not evaluate the faithfulness of model explanations, leaving open the question of whether multi-task training alone is sufficient to produce faithful XAI."*

**Về "Seeing Isn't Always Believing" (arXiv Jan 2026) — bằng chứng hỗ trợ narrative của mình:**
> *"Recent work by [V] demonstrates that Grad-CAM faithfulness significantly degrades for Vision Transformer architectures due to non-local attention behavior, motivating the need for supervision-based approaches that enforce localization during training rather than relying on post-hoc gradient attribution."*

**Giữ nguyên các sentences từ v8.0** cho CMPB Dec 2024 và Sci. Reports 2025.

---

## 2. CONTRIBUTION HIERARCHY (v10.0 — không đổi từ v8.0)

### Contribution #1 — PRIMARY (Empirical Finding, không ai có)
**"Multi-task training alone is insufficient for faithful XAI — segmentation supervision is the critical ingredient."**

Chứng minh qua Config A/B/C ablation. Finding: B ≈ A << C. Contribution này **hoàn toàn empirical** và không thể bị invalidate bởi bất kỳ paper nào kể cả HyFormer-Net.

### Contribution #2 — BENCHMARK
**"Benchmark đầu tiên so sánh 5 XAI methods với 5 GT-mask-based faithfulness metrics trên breast ultrasound."**

Khác biệt với Sci. Reports 2025: GT-mask-based (Dice/IoU/PG/EPG/Insertion-Deletion AUC vs GT tumor), không phải model-agnostic metrics trên natural images.

### Contribution #3 — FRAMEWORK
**MT-FaithXAI với Conditional Loss cho normal class** — novel loss design chưa paper nào đề cập.

### Contribution #4 — GENERALIZATION
**"First cross-dataset quantitative XAI faithfulness evaluation: BUSI → BUS-BRA + BUS-UCLM"**

Phân biệt rõ với HyFormer-Net: họ đo Dice dưới domain shift (performance generalization), mình đo XAI faithfulness metrics dưới domain shift — câu hỏi khoa học khác.

---

## 3. XAI METHODS — v10.0 (5 methods, giữ nguyên)

| # | Method | Category | Library | Ghi chú |
|---|---|---|---|---|
| **1** | **MT-FaithXAI (Ours)** | Faithful by design | — | Contribution chính |
| 2 | **Grad-CAM** | CNN gradient | pytorch-grad-cam | Baseline phổ biến nhất |
| 3 | **Grad-CAM++** | CNN gradient improved | pytorch-grad-cam | 1 dòng thêm |
| 4 | **SHAP GradientExplainer** | Game-theory | shap | ⚠️ Dùng GradientExplainer, KHÔNG phải DeepExplainer |
| 5 | **Gradient Attention Rollout** | Transformer-native | timm + pytorch-grad-cam | Swin-T specific |

---

## 4. XAI FAITHFULNESS METRICS — v10.0 (5 metrics)

### M1–M4: Không đổi từ v8.0
- **M1: Dice Score** — $\frac{2|\hat{M}_{0.5} \cap M_{gt}|}{|\hat{M}_{0.5}| + |M_{gt}|}$
- **M2: IoU** — $\frac{|\hat{M}_{0.5} \cap M_{gt}|}{|\hat{M}_{0.5} \cup M_{gt}|}$
- **M3: Pointing Game (PG)** — $\frac{1}{N}\sum_i \mathbb{1}[\arg\max(\hat{M}_i) \in M_{gt,i}]$
- **M4: Energy-based Pointing Game (EPG)** — $\frac{1}{N}\sum_i \frac{\sum_{(h,w) \in M_{gt,i}} \hat{M}_i^{h,w}}{\sum_{h,w} \hat{M}_i^{h,w}}$

### M5: Insertion-Deletion AUC (thay thế ROAD)

> **Lý do đổi tên từ v9.0:** "ROAD" (quantus library) có documented compatibility issues với Transformer architectures. "Insertion-Deletion AUC" là tên chuẩn trong literature, implement từ scratch ~30 dòng code, không phụ thuộc external library.

**Citation:** Petsiuk et al., "RISE: Randomized Input Sampling for Explanation of Black-box Models," BMVC 2018. Hoặc Samek et al., "Evaluating the Visualization of What a Deep Neural Network Has Learned," IEEE TNNLS 2017.

```python
# deletion_insertion_auc.py — implement từ scratch
import torch
import numpy as np

def compute_insertion_deletion_auc(model, image, heatmap, n_steps=50, device='cuda'):
    """
    Insertion AUC: bắt đầu từ blurred image, dần thêm pixels theo thứ tự heatmap cao → thấp
    Deletion AUC: bắt đầu từ original image, dần xóa pixels theo thứ tự heatmap cao → thấp
    
    Trả về: (insertion_auc, deletion_auc)
    Citation: Petsiuk et al., BMVC 2018 (RISE paper)
    """
    model.eval()
    H, W = image.shape[-2], image.shape[-1]
    n_pixels = H * W

    # Normalize heatmap → flat ranking
    heatmap_flat = heatmap.flatten()
    sorted_idx = torch.argsort(heatmap_flat, descending=True)

    # Baseline: Gaussian blurred image for insertion
    import torchvision.transforms.functional as TF
    baseline = TF.gaussian_blur(image.cpu(), kernel_size=51).to(device)

    steps = np.linspace(0, 1, n_steps)
    insertion_scores, deletion_scores = [], []

    with torch.no_grad():
        orig_logits = model(image.unsqueeze(0))[0]  # (logits, seg_map) → take logits
        pred_class = orig_logits.argmax().item()

        for frac in steps:
            n_mask = int(frac * n_pixels)
            mask = torch.zeros(n_pixels, device=device)
            if n_mask > 0:
                mask[sorted_idx[:n_mask]] = 1.0
            mask = mask.reshape(H, W).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
            mask = mask.expand_as(image.unsqueeze(0))

            # Insertion: baseline + top-k pixels from original
            ins_img = baseline.unsqueeze(0) * (1 - mask) + image.unsqueeze(0) * mask
            ins_score = torch.softmax(model(ins_img)[0], dim=-1)[0, pred_class].item()
            insertion_scores.append(ins_score)

            # Deletion: original - top-k pixels (replaced by baseline)
            del_img = image.unsqueeze(0) * (1 - mask) + baseline.unsqueeze(0) * mask
            del_score = torch.softmax(model(del_img)[0], dim=-1)[0, pred_class].item()
            deletion_scores.append(del_score)

    ins_auc = np.trapz(insertion_scores, steps)
    del_auc = np.trapz(deletion_scores, steps)
    return ins_auc, del_auc
```

> **Report trong paper:** Gộp thành một con số: `Ins-Del AUC = (Insertion_AUC - Deletion_AUC)` — cao hơn = faithful hơn. Hoặc báo cáo riêng lẻ cả hai.

---

## 5. BUS-UCLM EVAL PROTOCOL (⚠️ Thay đổi quan trọng v10.0)

### Vấn đề: Class imbalance 61% normal

BUS-UCLM gồm **683 ảnh**: 174 benign + 90 malignant + **419 normal (61%)**.

Normal images không có GT lesion mask → không thể tính Dice, IoU, PG, EPG, Insertion-Deletion AUC theo nghĩa XAI faithfulness.

### Protocol v10.0:

```python
# busuclm_dataset.py — Eval mode
class BUSUCLMDataset(Dataset):
    def __init__(self, root, mode='eval_xai', ...):
        """
        mode='eval_xai':
            → Chỉ load 264 ảnh CÓ LESION (174 benign + 90 malignant)
            → Dùng để tính tất cả 5 XAI faithfulness metrics
        
        mode='eval_all':
            → Load toàn bộ 683 ảnh
            → Dùng để tính classification accuracy (nếu cần)
        """
        if mode == 'eval_xai':
            self.images = [x for x in all_images if x['label'] != 'normal']
            # len = 264
        else:
            self.images = all_images
            # len = 683
```

### Cách trình bày trong paper:

> *"For BUS-UCLM cross-dataset evaluation, XAI faithfulness metrics (Dice, IoU, PG, EPG, Insertion-Deletion AUC) are computed exclusively on the 264 images with annotated lesions (174 benign, 90 malignant), as normal breast tissue images do not contain ground-truth lesion masks required for GT-mask-based faithfulness assessment. This strict evaluation protocol ensures that all reported metrics reflect true localization quality."*

---

## 6. EXPERIMENT PLAN — v10.0

### Phase 0: Setup (Tuần 1)

**Checklist (bổ sung từ v9.0):**
- [x] Network Volume 50 GB mount tại `/workspace`
- [x] `setup.sh` chạy thành công
- [x] GPU check: `torch.cuda.get_device_name(0)` → "NVIDIA RTX 4000 Ada Generation"
- [x] VRAM check: `torch.cuda.get_device_properties(0).total_memory / 1e9` → **21 GB** (thực tế)
- [x] BF16 test: `torch.zeros(1).to('cuda').to(torch.bfloat16)` không lỗi
- [x] BUSI: `len(train) == 546`, `len(val) == 78`, `len(test) == 156`
- [x] BUS-BRA: `len(dataset) == 1875`
- [x] BUS-UCLM: `len(all) == 683`, `len(lesion_only) == 264` ← **NEW v10.0**
- [ ] Verify `shap.GradientExplainer` hoạt động với Swin-T
- [ ] **[NEW v10.0]** Verify `compute_insertion_deletion_auc()` trên 5 ảnh test, output hợp lý
- [x] Conditional Loss: 1 normal batch → loss không NaN (**sau khi fix BF16 bug**)
- [x] 1 forward pass: `model(rand(2,3,224,224))` → shapes đúng
- [ ] WandB login OK

---

### Phase 1: Baselines (Tuần 2) — không đổi

| Exp | Model | Loss | Target |
|---|---|---|---|
| EXP-1.1 | DenseNet121 single-task | $L_{cls}$ | ~89.87% acc (reproduce) |
| EXP-1.2 | EfficientNet-B4 single-task | $L_{cls}$ | >90% acc |
| EXP-1.3 | **Swin-T single-task** | $L_{cls}$ | >91% acc → **Config A** |

---

### Phase 2: Multi-task Training (Tuần 3–4) — không đổi

**2A: Config B — chạy đầu tiên (insurance)**

Config B = Swin-T + decoder đầy đủ, nhưng $\lambda_1 = \lambda_2 = 0$. Expected: XAI metrics B ≈ A → finding chính.

**2B: Lambda tuning → tìm Config C**

| Exp | λ₁ (Dice) | λ₂ (BCE) | Metric |
|---|---|---|---|
| EXP-2.1 | 0.3 | 0.3 | Acc + Dice + IoU |
| EXP-2.2 | **0.5** | **0.5** | Acc + Dice + IoU ← Default |
| EXP-2.3 | 0.7 | 0.3 | Acc + Dice + IoU |
| EXP-2.4 | 0.3 | 0.7 | Acc + Dice + IoU |

---

### Phase 3: XAI Evaluation (Tuần 5–6)

**3A: BUSI test set (156 ảnh) — 5 methods × 5 metrics**

| Exp | Method | M1 Dice | M2 IoU | M3 PG | M4 EPG | M5 Ins-Del AUC |
|---|---|---|---|---|---|---|
| EXP-3.1 | MT-FaithXAI (Ours) | ✅ | ✅ | ✅ | ✅ | ✅ |
| EXP-3.2 | Grad-CAM | — | — | ✅ | ✅ | ✅ |
| EXP-3.3 | Grad-CAM++ | — | — | ✅ | ✅ | ✅ |
| EXP-3.4 | SHAP GradientExplainer | — | — | ✅ | ✅ | ✅ |
| EXP-3.5 | Gradient Attention Rollout | — | — | ✅ | ✅ | ✅ |

> Dice/IoU chỉ tính được cho Ours vì output là segmentation map trực tiếp.

**3B: BUS-BRA (1,875 ảnh) — Repeat 5 methods**

**3C: BUS-UCLM (264 lesion images) — Repeat 5 methods** ← **Thay đổi v10.0: 264, không phải 683**

---

### Phase 4A: Config A/B/C Ablation (Tuần 5–6, song song Phase 3)

| Config | Model | Loss | XAI metrics |
|---|---|---|---|
| A | Single-task Swin-T | $L_{cls}$ | PG, EPG, Ins-Del AUC |
| B | Multi-task, λ=0 | $L_{cls}$ | PG, EPG, Ins-Del AUC |
| **C** | **Multi-task, λ=0.5** | $L_{cls} + L_{dice} + L_{bce}$ | PG, EPG, Ins-Del AUC, Dice, IoU |

**Expected finding (key claim):**

| Config | Acc | Dice | PG | EPG | Ins-Del AUC |
|---|---|---|---|---|---|
| A: Single-task | ~90% | N/A | ~42% | ~36% | Low |
| B: MT, no supervision | ~91% | ~28%* | ~43% | ~37% | Low |
| **C: MT, WITH supervision** | **~92%** | **~68%** | **~75%** | **~70%** | **High** |

*B ≈ A cho XAI metrics → **đây là finding chính của paper***

**✅ CONFIRMED — Quick check 2026-04-04 (seed=42, 32 samples, BUSI test set):**

| Config | Acc | Dice (ours) | PG (ours) | EPG (ours) |
|---|---|---|---|---|
| A | 0.853 | 0.000 | 0.000 | 0.000 |
| B | 0.891 | 0.119 | 0.062 | 0.087 |
| **C (λ=0.5)** | **0.904** | **0.638** | **0.781** | **0.349** |

→ B≈A<<C replicate trên BUS-BRA và BUS-UCLM (cross-dataset quick check cùng ngày).

---

### Phase 4B: Component Ablation (Tuần 7) — không đổi

| Exp | Config | Mục đích |
|---|---|---|
| EXP-4.1 | w/o skip connections | Impact lên Dice/IoU |
| EXP-4.2 | w/o class weight | Impact lên Accuracy |
| EXP-4.3 | Dice only (λ₂=0) | BCE có cần thiết không |
| EXP-4.4 | Normal dùng Option A (bỏ) | Validate Conditional Loss |
| **EXP-4.5** | **Full MT-FaithXAI** | **Best config** |

---

### Phase 5: Cross-dataset (Tuần 8)

| Exp | Train | Test | Metrics | Ghi chú |
|---|---|---|---|---|
| EXP-5.1 | BUSI | BUS-BRA (1,875 ảnh) | Acc, Dice, IoU, PG, EPG, Ins-Del AUC | Chạy A/B/C để replicate ablation finding |
| EXP-5.2 | BUSI | **BUS-UCLM (264 lesion ảnh)** | Acc, Dice, IoU, PG, EPG, Ins-Del AUC | **264, không phải 683** |

**Script:** `bash scripts/run_crossdataset.sh --mode full --exp cross_YYYYMMDD`

**Mục tiêu:** XAI faithfulness (Dice/PG) của `ours` Config C vẫn cao trên cross-dataset → Contribution #4.

**⚠️ Lưu ý framing:** Acc drop lớn trên BUS-UCLM (0.904→0.663) là expected (zero-shot).
Paper focus vào **XAI faithfulness generalization**, không phải classification generalization
— differentiate rõ với HyFormer-Net (Section 1.4).

**✅ Quick check 2026-04-04 (seed=42, 32 samples, no SHAP, no Ins-Del):**

| | BUSI Dice | BUS-BRA Dice | UCLM Dice |
|---|---|---|---|
| A | 0.000 | 0.000 | 0.000 |
| B | 0.119 | 0.148 | 0.049 |
| **C** | **0.638** | **0.734** | **0.470** |

→ BUS-BRA Config C Dice *cao hơn* BUSI (0.734 vs 0.638) — framework generalizes tốt.

---

### Phase 6: SOTA Comparison (Tuần 9) — không đổi

| Method | Acc | Dice/IoU | XAI Eval? |
|---|---|---|---|
| DNBCD (DenseNet121) | 89.87% | N/A | ❌ |
| CMPB Dec 2024 multi-task | ~82% F1 | 81.95% DSC | ❌ |
| MTL-OCA (Frontiers Apr 2025) | — | — | ❌ |
| HyFormer-Net (preprint) | 93.2% | 76.1% | ⚠️ IoU self-only |
| **MT-FaithXAI (Ours)** | **≥91%?** | **≥65%?** | **✅ 5 metrics, 5 methods** |

> **Key differentiator:** Cột cuối cùng. Tất cả SOTA đều ❌ hoặc ⚠️.

---

## 7. RISK REGISTER v10.0

### R1 — HyFormer-Net được accept journal trước khi submit 🟠
**Xác suất:** Trung bình (5 tháng chưa accept — có thể đang trong revision)
**Mitigation:**
- Fast Track (10 tuần) → submit tháng 6/2026
- Related Work sentence đã có (Section 1.4)
- Contribution #1 (A/B/C ablation) độc lập hoàn toàn

---

### R2a — Claim "first cross-dataset XAI faithfulness" vẫn valid sau HyFormer-Net 🟢
**Trạng thái v10.0:** ✅ An toàn  
HyFormer-Net đo **Dice under domain shift** (performance), không đo **XAI faithfulness under domain shift**. Contribution #4 của mình hoàn toàn khác biệt. Related Work sentence đã differentiate (Section 1.4).

### R2b — BUS-UCLM 61% normal class ảnh hưởng kết quả 🟠
**Xác suất:** Cao nếu không xử lý đúng
**Mitigation:** ✅ Đã xử lý trong v10.0: chỉ eval 264 lesion images. Cần explicit statement trong paper (Section 5 đã có template wording).

---

### R3 — SHAP GradientExplainer với Swin-T quá chậm 🟠
**Mitigation:**
```python
background = train_data[:50]   # Giảm từ 200 → 50
explainer = shap.GradientExplainer(model, background)
shap_values = explainer.shap_values(test_data[:100])  # Subsample nếu cần
```
Nếu vẫn chậm: báo cáo runtime như metric phụ → "SHAP: 45s/image vs GradCAM: 0.1s/image" — thực ra là điểm cộng cho narrative về practical tradeoff.

---

### R4 — Insertion-Deletion AUC implementation có bug 🟡
**Xác suất:** Thấp nếu test kỹ
**Mitigation:**
- Verify trên 5 ảnh: Deletion AUC phải giảm monotonically khi xóa dần pixels theo heatmap ranking
- Sanity check: Insertion AUC của random heatmap ≈ 0.5; của perfect heatmap ≈ 1.0
- Test GradCAM trước, sau đó áp dụng cho tất cả methods

---

### R5 — Kết quả thực nghiệm không match expected 🟡
**Xác suất:** Thấp (nếu implementation đúng)
**Fallback narrative:** "Ours là duy nhất có GT-mask-based Dice/IoU — methods khác không thể đo được điều này" vẫn valid ngay cả khi PG thấp hơn expected.

---

### R6 — Paper mới 2026 invalidate claim trước khi submit 🟡 ← **MỚI v10.0**
**Xác suất:** Thấp nhưng không bằng 0 (field đang nóng)  
**Mitigation:**
- Monitor arXiv keyword: "XAI faithfulness breast ultrasound", "segmentation supervised XAI"
- Nếu paper mới xuất hiện: differentiate bằng dataset scope (BUSI+BUS-BRA+BUS-UCLM), A/B/C ablation design, và Insertion-Deletion AUC combination
- Fast Track giảm thiểu exposure window

---

## 8. HARDWARE — RTX 4000 Ada (không đổi từ v9.0)

| Spec | RTX 4000 Ada | Ghi chú |
|---|---|---|
| VRAM | 20 GB | batch=32 safe |
| Precision | BF16 native | Stable hơn FP16 |
| Time/run (50 epochs BUSI) | ~18 phút | 5× faster vs Kaggle T4 |
| Chi phí ước tính total | ~$10–15 | Training + debug + storage |

---

## 9. CODE STRUCTURE (v12.0, flat modules)

```
mt_faithxai/                     ← repo root, chạy python từ đây
├── data/
│   ├── __init__.py
│   ├── fake_dataset.py          ← FakeDataset cho fast_dev_run
│   ├── busi_dataset.py
│   ├── busbra_dataset.py
│   └── busuclm_dataset.py       ← mode='eval_xai' → 264 lesion images
│                                   mode='eval_all'  → 683 total images
├── models/
│   ├── __init__.py
│   ├── swin_encoder.py
│   ├── seg_decoder.py           ← Với Attention Gate
│   └── mt_faithxai.py
├── losses/
│   ├── __init__.py
│   └── conditional_loss.py
├── xai/
│   ├── __init__.py
│   ├── gradcam_methods.py       ← GradCAM, GradCAM++, Attention Rollout
│   ├── shap_gradient.py         ← GradientExplainer
│   ├── insertion_deletion_auc.py ← Petsiuk et al. 2018
│   └── metrics.py               ← Dice, IoU, PG, EPG
├── utils/
│   ├── __init__.py
│   ├── checkpoint.py
│   ├── seed.py                  ← set_seed(42/123/456)
│   └── cloud_backup.py
├── configs/
│   ├── config_a.yaml
│   ├── config_b.yaml
│   ├── config_c_0.3_0.3.yaml
│   ├── config_c_0.5_0.5.yaml   ← Default best
│   ├── config_c_0.7_0.3.yaml
│   └── config_c_0.3_0.7.yaml
├── scripts/
│   ├── setup.sh                 ← RunPod: clone + download data + install
│   ├── restart.sh               ← RunPod: resume từ last.pth
│   └── run_all.sh               ← RunPod: chạy toàn bộ experiments
├── train.py
├── evaluate_model.py            ← classification metrics: Acc, P, R, F1, AUC, Specificity, CM
├── evaluate_xai.py              ← XAI faithfulness: 5 methods × 5 metrics; BUS-UCLM 264 ảnh
├── ablation.py                  ← so sánh A/B/C + λ variants → Table 1 + Table 2
├── requirements.txt             ← RunPod (CUDA)
├── requirements_local.txt       ← local Windows (CPU-only)
├── .env.example
└── .gitignore
```

---

## 10. REQUIREMENTS.TXT (không đổi từ v9.0)

```txt
torch==2.2.1
torchvision==0.17.1
timm==1.0.3
albumentations==1.4.3
Pillow==10.2.0
opencv-python==4.9.0.80
grad-cam==1.5.0
shap==0.45.0
torchmetrics==1.3.2
scikit-image==0.22.0
scikit-learn==1.4.1.post1
wandb==0.16.4
huggingface_hub==0.21.4
pyyaml==6.0.1
tqdm==4.66.2
numpy==1.26.4
pandas==2.2.1
matplotlib==3.8.3
seaborn==0.13.2
gdown==5.1.0
```

> **Lưu ý:** Không cần `quantus` nữa — Insertion-Deletion AUC implement from scratch, không phụ thuộc external library.

---

## 11. TIMELINE v10.0 (Fast Track — 10 tuần)

| Phase | Compute | Thực tế (code+debug) | Milestone |
|---|---|---|---|
| 0: Setup + data | ~30 phút | **3–4 ngày** | Repo + 3 datasets ready, Ins-Del AUC verified |
| 1: Baselines (3 models × 3 seeds) | ~1 giờ | **2–3 ngày** | Config A checkpoint |
| 2: MT training (Config B + C × 3 seeds) | ~2.5 giờ | **5–7 ngày** | Config B, C checkpoints |
| 3+4A: XAI eval + A/B/C ablation | ~1 giờ | **3–4 ngày** | Main table + A/B/C finding |
| 4B: Component ablation | ~45 phút | **2–3 ngày** | Ablation table |
| 5: Cross-dataset (BUS-BRA + BUS-UCLM 264) | ~30 phút | **1–2 ngày** | Generalization results |
| 6: SOTA comparison | 0 compute | **1 ngày** | Final tables |
| Writing + revision | — | **3–4 tuần** | Draft → submission |
| **Tổng GPU** | **~5.5 giờ** | — | **~$3–5** |
| **Submit** | — | **~Tuần 10** | **BSPC (tháng 6/2026)** |

---

## 12. PAPER STRUCTURE (v10.0)

```
Title: "Faithful or Deceptive? Benchmarking XAI Faithfulness for Breast
        Ultrasound via Segmentation-Supervised Multi-Task Learning"

Abstract:
  - Hook: "XAI washing — high accuracy ≠ faithful explanations"
  - Gap: No GT-mask-based XAI faithfulness benchmark trên breast US
  - Method: MT-FaithXAI + 5 methods × 5 metrics benchmark
  - Key finding: "Multi-task architecture alone does not improve faithfulness
                  (Config B ≈ A); segmentation supervision is critical (C >> B)"
  - Results: Best across all 5 metrics, validated on BUSI + BUS-BRA + BUS-UCLM

1. Introduction
2. Related Work
   2.1 Multi-task seg+cls (CMPB 2024, MedIA 2025, MTL-OCA 2025, HyFormer-Net)
   2.2 XAI methods in medical imaging
   2.3 Quantitative XAI faithfulness evaluation
       → Sci Reports 2025 (model-agnostic, natural images)
       → "Seeing Isn't Always Believing" (Jan 2026, GradCAM + ViT)  ← NEW v10.0
   2.4 Gap analysis table

3. Methodology
   3.1 Problem formulation
   3.2 MT-FaithXAI (Swin-T + decoder + Attention Gate)
   3.3 Conditional Loss (Option C)
   3.4 XAI benchmark: 5 methods, 5 metrics
       → M5: Insertion-Deletion AUC (Petsiuk et al. 2018)

4. Experiments
   4.1 Datasets: BUSI + BUS-BRA + BUS-UCLM (264 lesion images)
   4.2 Implementation (RTX 4000 Ada, bf16, hyperparams)
   4.3 Config A/B/C ablation ← SECTION NỔI BẬT NHẤT
   4.4 Classification performance comparison (Table A)
       → Config A vs B vs C vs C-variants
       → Metrics: Acc, Precision, Recall, F1-weighted, F1-macro, AUC, Specificity
       → Confusion matrix cho config C best
   4.5 XAI faithfulness benchmark (Table B — 5×5)
       → 5 XAI methods × 5 metrics trên BUSI test set
   4.6 Classification + segmentation vs SOTA (Table C)
       → So sánh với DNBCD, CMPB 2024, MTL-OCA, HyFormer-Net
   4.7 Component ablation (λ sensitivity)
   4.8 Cross-dataset generalization XAI faithfulness
       → BUSI → BUS-BRA, BUS-UCLM (264 lesion)
   4.9 Qualitative examples

5. Discussion
6. Conclusion
```

---

## 13. GIT WORKFLOW (cập nhật v13.0 — 2026-03-30)

```bash
# Local:
git add .
git commit -m "feat: ..."
git push origin main

# RunPod — pod mới (git clone + setup):
git clone <repo-url> /workspace/mt_faithxai
cd /workspace/mt_faithxai && bash setup.sh
# setup.sh sẽ: verify /workspace/.venv, skip download (data đã có), verify counts

# RunPod — dev run (verify pipeline):
bash scripts/run_all.sh --mode dev     # 6 configs × seed=42 × 2 epochs, all phases

# RunPod — full run (2 bước):
# Bước 1: Train tất cả + chỉ classification eval (~3.5h)
bash scripts/run_all.sh --mode full --phase train_eval --exp full_$(date +%Y%m%d)

# → Kiểm tra accuracy trước khi tiếp tục:
cat results/full_*/classification_metrics.csv   # Config C phải ≥ 88% Acc

# Bước 2: XAI eval + ablation (~2h) — chỉ chạy khi accuracy OK
bash scripts/run_all.sh --mode full --phase xai --exp full_<YYYYMMDD>  # cùng --exp ở Bước 1
```

**`--phase` options:**
| Flag | Train | evaluate_model | evaluate_xai | ablation |
|---|---|---|---|---|
| `train_eval` | ✅ | ✅ | ❌ | ❌ |
| `xai` | ❌ | ❌ | ✅ | ✅ |
| `all` (default) | ✅ | ✅ | ✅ | ✅ |

---

## 14. CHECKLIST TRƯỚC KHI CHẠY PHASE ĐẦU TIÊN (v13.0 — cập nhật 2026-03-30)

- [x] Network Volume 50 GB mount tại `/workspace`
- [x] `setup.sh` chạy thành công (5/5 pass)
- [x] `torch.cuda.get_device_name(0)` → "NVIDIA RTX 4000 Ada Generation"
- [x] VRAM **21 GB** (thực tế)
- [x] BF16 test OK
- [x] BUSI: train=546, val=78, test=156
- [x] BUS-BRA: 1875 ảnh
- [x] BUS-UCLM: **`len(lesion_only) == 264`** ✔
- [ ] **Insertion-Deletion AUC sanity check trên 5 ảnh**
  - [ ] Deletion AUC (GradCAM) < Deletion AUC (random) → GradCAM meaningful
  - [ ] Insertion AUC (random heatmap) ≈ 0.5 ± 0.1
- [x] Swin-T pretrained load OK
- [x] Conditional Loss: 1 normal batch → không NaN (**fix BF16 bug 2026-03-30**)
- [x] 1 forward pass: shapes đúng
- [ ] WandB login OK
- [ ] Checkpoint save/load test: loss match
- [x] `run_all.sh` 1-epoch real data: train=1.87, val=1.51 ✔

---

## 15. THAY ĐỔI TỪ v9.0 → v10.0

| # | Thay đổi | Lý do |
|---|---|---|
| 1 | **BUS-UCLM eval: 264 thay vì 683** | 61% normal không có GT mask |
| 2 | **Insertion-Deletion AUC** thay "Deletion-AUC" | Tên chuẩn; cite Petsiuk et al. 2018 |
| 3 | **Bỏ `quantus`** khỏi requirements | Implement from scratch |
| 4 | Related Work sentences mới (3 papers) | HyFormer-Net, MTL-OCA, Jan 2026 |
| 5 | Risk Register: R2a/R2b + R6 mới | BUS-UCLM imbalance + watch new papers |
| 6 | **Package rename: `xai_research` → `mt_faithxai`** | Thống nhất với tên framework |
| 7 | **Section 15.5: RunPod Resume Mechanism** | Pod stop → resume không mất progress |
| 8 | **Fix data paths: local đã có sẵn, RunPod download qua setup.sh** | Đúng tên thư mục thực tế |
| 9 | **Fix BUSBRADataset: label từ CSV cột Pathology** | Filename không chứa label |
| 10 | **Fix BUSUCLMDataset: image+mask từ raw/, label từ separated/** | separated/ không có masks |
| 11 | **Thêm `utils/` vào package structure + mkdir** | checkpoint.py + cloud_backup.py |

## 15D. THAY ĐỔI v13.1 → v14.0 (RunPod Session 3 — 2026-04-03)

> **Lý do:** Training không hội tụ (loss tăng) + overfit sớm → debug và fix toàn bộ training pipeline.

| # | Thay đổi | Lý do |
|---|---|---|
| 1 | **Class weights [1.0, 2.08, 3.29]** vào tất cả configs | BUSI imbalanced: benign 56% / malignant 27% / normal 17% → loss oscillate |
| 2 | **Gradient clipping `max_norm=1.0`** trong `train.py` | Gradient explosion khi class weights amplify minority class loss |
| 3 | **Best checkpoint `seed{N}_best.pth`** lưu riêng | Tránh mất model tốt nhất khi training tiếp tục diverge |
| 4 | **Early stopping implement thật** (patience=10) | Config có field nhưng code chưa dùng; model overfit từ epoch 12 |
| 5 | **Augmentation mạnh hơn**: +VerticalFlip, Rotate(±15°), GaussNoise, ElasticTransform | Dataset nhỏ 546 ảnh → augmentation là regularizer quan trọng nhất |
| 6 | **Differential LR**: encoder=`1e-5`, decoder+cls=`1e-4` | Pretrained Swin-T cần LR thấp hơn 10× để không forget features |
| 7 | **Weight decay** `1e-4` → `5e-4` | L2 regularization mạnh hơn cho dataset nhỏ |
| 8 | **Label smoothing 0.1** trong `ConditionalLoss` | Hard labels → overconfident model → generalize kém |
| 9 | **Cls head đơn giản hơn**: 768→512→256→3 → **768→256→3** | 2 hidden layers thừa với 546 ảnh; 1 layer đủ |
| 10 | **LR warmup 5 epochs** (LinearLR 0.1→1.0) + CosineAnnealingLR | Ổn định early training; tránh spike loss ở epoch 1-3 |
| 11 | **Scheduler state** lưu vào checkpoint | Resume đúng LR schedule khi pod restart |
| 12 | **`matplotlib.use('Agg')`** trong `evaluate_model.py` | Headless server hang ở `plt.figure()` không có display |
| 13 | **`torch.amp.autocast('cuda', ...)`** thay deprecated API | Deprecation warning từ PyTorch mới |
| 14 | **Bỏ `--phase` arg** không dùng trong `train.py` | Dead code |
| 15 | **GPU thực tế: RTX 4090** (không phải RTX 4000 Ada như plan cũ) | Pod mới |

### Implementation details thực tế (dùng cho paper Section 4.2)

```
Optimizer  : AdamW
LR         : encoder=1e-5, decoder+cls_head=1e-4
Scheduler  : LinearLR warmup (5 epochs, 0.1→1.0) + CosineAnnealingLR (45 epochs, eta_min=1e-6)
Weight decay: 5e-4
Batch size : 32
Precision  : BF16
Grad clip  : max_norm=1.0
Loss       : CrossEntropy(label_smoothing=0.1, class_weights=[1.0,2.08,3.29]) + λ1·Dice + λ2·BCE
Augment    : Resize(224), HFlip(0.5), VFlip(0.2), Rotate(±15°,0.5),
             BrightnessContrast(0.4), GaussNoise(0.2), ElasticTransform(0.2)
Early stop : patience=10 (monitor val_loss)
Cls head   : AdaptiveAvgPool → 768→256→3 (BN, ReLU, Dropout=0.3)
```

### Kết quả verify Config C (seed=42, 2026-04-03)
- Best val_loss: **0.5876** (epoch 36, early stop epoch 46)
- Test Accuracy: **86.54%**, F1-weighted: **86.53%**, AUC: **94.74%**

---

## 15C. THAY ĐỔI v13.0 → v13.1 (RunPod Session 2 — 2026-03-30)

| # | Thay đổi | Lý do |
|---|---|---|
| 1 | **Bug fix `shap_gradient.py`**: xử lý shape ndarray `(1,C,H,W,num_classes)` từ shap 0.45 | shap 0.45 trả về ndarray thay vì list; code cũ raise `ValueError` |
| 2 | **`scripts/run_all.sh`**: thêm `--exp EXP_NAME`, results vào `/workspace/results/{EXP_NAME}/` | Gom kết quả mỗi lần chạy thành 1 experiment; không bị overwrite |
| 3 | **`train.py`**: per-epoch checkpoint lưu `epoch`, `model_state_dict`, `optimizer_state_dict`, `val_loss` | Resume chính xác từng epoch khi pod bị ngắt |
| 4 | **`train.py`**: auto-resume nếu `seed{N}_last.pth` tồn tại (không phải `fast_dev_run`) | Pod restart → tiếp tục mà không cần `--resume` thủ công |
| 5 | **`train.py`**: skip-if-complete — bỏ qua train nếu `epoch >= total_epochs` | `run_all.sh` gọi lại sau khi resume không cần kiểm tra ngoài |
| 6 | **`run_all.sh`**: resume check bằng `torch.load` đọc epoch, skip/resume in rõ | Consistency giữa shell script và Python train logic |
| 7 | **`train.py`**: tqdm progress bar trên batch loop + `pbar.set_postfix(loss=...)` | Theo dõi loss real-time; biết có stuck hay không |
| 8 | **`train.py`**: timestamp `[HH:MM:SS]` trên mọi dòng log epoch | Ước tính tốc độ train mà không cần WandB |
| 9 | **`run_all.sh`**: `[X/N configs]` header + `→ evaluate_model...` / `→ evaluate_xai...` markers | Biết đang ở bước nào trong pipeline |
| 10 | **Dev run completed**: finding C >> B > A (XAI faithfulness) — đúng hướng | Kết quả dev confirm hypothesis; sẵn sàng full run |

### Kết quả dev run (seed=42, 2 epochs)
- Config A (single-task): baseline XAI
- Config B (MT, λ=0): không cải thiện so với A
- Config C variants (λ>0): XAI faithfulness tốt hơn rõ rệt (C >> B > A)
- Classification accuracy: C ≥ A — multi-task không làm giảm classification

### Trạng thái file sau Session 2
```
losses/conditional_loss.py   ← BF16+BCE fix (Session 1)
xai/shap_gradient.py         ← shap 0.45 shape fix (Session 2)
train.py                     ← per-epoch ckpt + auto-resume + tqdm + timestamp
scripts/run_all.sh           ← EXP_NAME + resume check + progress markers
configs/*.yaml               ← busuclm_root đúng (Session 1)
setup.sh                     ← 5-step verify + Drive IDs (Session 1)
```

---

## 15B. THAY ĐỔI v12.0 → v13.0 (RunPod Session 1 — 2026-03-30)

| # | Thay đổi | Lý do |
|---|---|---|
| 1 | **`setup.sh` hoàn chỉnh** với Drive IDs, 5-step verify | File trống trước khi lên pod |
| 2 | **Bug fix `conditional_loss.py`**: `F.binary_cross_entropy` trong `torch.amp.autocast(enabled=False)` | BF16 autocast không cho phép BCE trực tiếp |
| 3 | **Fix `configs/*.yaml`**: `busuclm_root: /workspace/data` (thay `/workspace/data/BUSUCLM`) | BUS-UCLM zip extract thẳng vào `/workspace/data/`, không qua subfolder |
| 4 | **`scripts/run_all.sh`**: `PYTHON_BIN` default → `/workspace/.venv/bin/python` | venv ở `/workspace`, không phải `/root` |
| 5 | **`.venv` chuyển sang `/workspace/.venv`** (5.4 GB, persistent) | Tránh reinstall khi tạo pod mới |
| 6 | **Storage map rõ ràng**: `/workspace` = persistent, `/root` = ephemeral | Biết cái gì mất/còn khi restart |
| 7 | **`HF_HUB_ENABLE_HF_TRANSFER=0`** trong setup.sh và run_all.sh | Tránh lỗi download pretrained Swin-T |

### Storage map (thực tế, cập nhật 2026-03-30)

```
/workspace/                  ← Network Volume (PERSISTENT — sống qua pod stop/restart)
  .venv/                     ← Python venv 5.4 GB (torch, timm, shap, ...)
  data/
    Dataset_BUSI_with_GT/    ← BUSI (204 MB)
    BUSBRA/                  ← BUS-BRA (134 MB)
    BUSUCLM/                 ← BUS-UCLM (673 MB)
  mt_faithxai/               ← REPO (persistent, git clone 1 lần duy nhất)
    checkpoints/             ← Model weights, gitignored (/checkpoints/**)
      config_a/seed42_last.pth
      config_b/seed42_last.pth
      config_c_*/seed42_last.pth
    results/                 ← CSV + PNG, gitignored (/results/**)
      dev_20260330/          ← Dev run results (seed=42, 2 epochs)
    ... (source code)

/root/                       ← Overlay (EPHEMERAL — mất khi pod stop, bỏ qua)
```

> **Canonical working directory:** `/workspace/mt_faithxai/`
> `SAVE_ROOT` và `RESULTS_DIR` trong `run_all.sh` dùng `${PROJECT_ROOT}/...`
> → tự động đúng bất kể repo clone ở đâu.

### Restart checklist (pod mới — nếu repo bị mất)
```bash
# Chỉ cần nếu /workspace/mt_faithxai/ không tồn tại:
git clone <repo-url> /workspace/mt_faithxai
cd /workspace/mt_faithxai && bash setup.sh   # ~30 giây, skip download data
```

### Workflow bình thường (pod restart, repo còn nguyên)
```bash
cd /workspace/mt_faithxai
bash scripts/run_all.sh --mode full   # tiếp tục từ checkpoint tự động
```

---

## 15A. THAY ĐỔI TỪ v11.0 → v12.0

| # | Thay đổi | Lý do |
|---|---|---|
| 1 | **Workflow 2 giai đoạn rõ ràng**: Local (test) → RunPod (train thật) | Tránh nhầm lẫn khi implement |
| 2 | **Data local path**: `workspace\data\` (ngoài repo) thay vì `mt_faithxai\data\` | Data không nằm trong repo, không commit |
| 3 | **DEFAULT_ROOT** cả 3 dataset class cập nhật → `workspace\data\` | Chạy verify script trực tiếp không cần override |
| 4 | **Section 16.1** mô tả rõ 2 môi trường với box diagram | Dễ nhìn, rõ scope mỗi giai đoạn |
| 5 | **Section 16.2** tách data root ra ngoài repo tree | Đúng thực tế, tránh vô tình commit data |

---

## 15.5. RUNPOD RESUME MECHANISM (v11.0)

> **Vấn đề:** RunPod pod có thể bị stop bất cứ lúc nào (hết tiền, timeout, lỗi). Plan cũ chỉ có `--resume` arg nhưng không có code thực sự.

### Chiến lược 3 lớp

```
Lớp 1: Epoch checkpoint   → /workspace/checkpoints/<exp>/last.pth  (mỗi epoch)
Lớp 2: Best checkpoint    → /workspace/checkpoints/<exp>/best.pth  (khi val_loss tốt nhất)
Lớp 3: WandB artifact     → upload best.pth sau mỗi lần save       (cloud backup)
```

Network Volume 50GB tại `/workspace` persist qua pod restart → Lớp 1+2 đủ để resume.
WandB artifact (Lớp 3) backup khi Volume bị xóa hoặc tạo pod mới.

---

### `utils/checkpoint.py`

```python
# utils/checkpoint.py
import os
import torch

def save_checkpoint(state, save_dir, filename):
    """
    state = {
        'epoch': int,
        'model_state_dict': ...,
        'optimizer_state_dict': ...,
        'scheduler_state_dict': ...,
        'best_val_loss': float,
        'config': dict,
        'seed': int,
    }
    """
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    torch.save(state, path)
    return path

def load_checkpoint(path, model, optimizer=None, scheduler=None):
    """Load checkpoint. Trả về epoch tiếp theo và best_val_loss."""
    ckpt = torch.load(path, map_location='cpu')
    model.load_state_dict(ckpt['model_state_dict'])
    if optimizer and 'optimizer_state_dict' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    if scheduler and 'scheduler_state_dict' in ckpt:
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
    start_epoch   = ckpt['epoch'] + 1          # tiếp tục từ epoch kế tiếp
    best_val_loss = ckpt.get('best_val_loss', float('inf'))
    print(f"[Checkpoint] Resumed from epoch {ckpt['epoch']} | best_val_loss={best_val_loss:.4f}")
    return start_epoch, best_val_loss
```

---

### `utils/cloud_backup.py`

```python
# utils/cloud_backup.py
import os

def backup_to_wandb(local_path, artifact_name, run):
    """
    Upload checkpoint lên WandB artifact.
    Chỉ gọi khi best.pth được update.

    Cách dùng:
        from utils.cloud_backup import backup_to_wandb
        backup_to_wandb('/workspace/checkpoints/config_c/best.pth',
                        'config_c_best', wandb_run)
    """
    try:
        import wandb
        artifact = wandb.Artifact(artifact_name, type='model')
        artifact.add_file(local_path)
        run.log_artifact(artifact)
        print(f"[WandB] Uploaded {local_path} → artifact '{artifact_name}'")
    except Exception as e:
        print(f"[WandB] Backup failed (non-fatal): {e}")

def restore_from_wandb(artifact_name, version='latest', download_dir='/workspace/checkpoints'):
    """
    Download checkpoint từ WandB khi Volume bị mất.

    Cách dùng khi tạo pod mới:
        python -c "from utils.cloud_backup import restore_from_wandb; restore_from_wandb('config_c_best')"
    """
    try:
        import wandb
        api  = wandb.Api()
        art  = api.artifact(f"{artifact_name}:{version}")
        path = art.download(root=download_dir)
        print(f"[WandB] Restored to {path}")
        return path
    except Exception as e:
        print(f"[WandB] Restore failed: {e}")
        return None
```

---

### `train.py` — Resume logic (bổ sung vào phần đầu training loop)

```python
# Trong main() của train.py, thêm sau khi khởi tạo model/optimizer/scheduler:

start_epoch   = 0
best_val_loss = float('inf')

if args.resume:
    from utils.checkpoint import load_checkpoint
    start_epoch, best_val_loss = load_checkpoint(
        args.resume, model, optimizer, scheduler
    )
    print(f"[Resume] Tiếp tục từ epoch {start_epoch}")

# Training loop
for epoch in range(start_epoch, cfg['training']['epochs']):
    # ... train 1 epoch ...

    # Save last.pth mỗi epoch
    from utils.checkpoint import save_checkpoint
    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_val_loss': best_val_loss,
        'config': cfg,
        'seed': args.seed,
    }
    save_checkpoint(state, save_dir, 'last.pth')

    # Save best.pth + WandB backup khi val_loss tốt hơn
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        save_checkpoint(state, save_dir, 'best.pth')
        if not args.fast_dev_run and wandb_run:
            from utils.cloud_backup import backup_to_wandb
            backup_to_wandb(os.path.join(save_dir, 'best.pth'),
                            f"{cfg['wandb']['project']}-{exp_name}-best", wandb_run)
```

---

### `scripts/restart.sh` — Script dùng khi pod restart

```bash
#!/bin/bash
# restart.sh — chạy khi pod bị stop và bật lại
set -e

cd /workspace/mt_faithxai
source .venv/bin/activate     # activate venv Python 3.12
git pull origin main          # lấy code mới nhất

# Tìm checkpoint gần nhất để resume
LAST_CKPT=$(find /workspace/checkpoints -name "last.pth" | sort | tail -1)

if [ -z "$LAST_CKPT" ]; then
    echo "[restart] Không tìm thấy checkpoint — bắt đầu từ đầu"
    python train.py --config configs/config_c_0.5_0.5.yaml --seed 42
else
    echo "[restart] Resume từ: $LAST_CKPT"
    python train.py --config configs/config_c_0.5_0.5.yaml --seed 42 --resume "$LAST_CKPT"
fi
```

---

### Workflow khi RunPod bị stop

```
Pod stop giữa training
        ↓
1. Bật pod mới (hoặc restart pod cũ)
        ↓
2. Network Volume vẫn còn → /workspace/checkpoints/.../last.pth tồn tại
        ↓
3. bash /workspace/mt_faithxai/scripts/restart.sh
        ↓
4. Train tiếp từ epoch bị ngắt, optimizer state giữ nguyên
        ↓
Volume bị mất hoàn toàn? → restore_from_wandb('config_c_best') rồi resume
```

### Bổ sung Checklist Phase 0

- [ ] `save_checkpoint` + `load_checkpoint` test: save epoch 0 → load → `start_epoch == 1` ✅
- [ ] `backup_to_wandb` test: upload 1 file nhỏ lên WandB artifact không lỗi ✅
- [ ] `restart.sh` test: chạy khi có `last.pth` → in đúng path ✅

---

## 15.6. RUN MODES — 4 chế độ chạy

Cả `train.py` và `evaluate_xai.py` đều hỗ trợ độc lập để linh hoạt khi debug, re-run, hoặc chạy trên pod tiết kiệm thời gian.

### Chế độ 1: Train only

```bash
# Train mới hoàn toàn
python train.py --config configs/config_c_0.5_0.5.yaml --seed 42

# Train mới với fast_dev_run (local CPU test)
python train.py --config configs/config_c_0.5_0.5.yaml --seed 42 --fast_dev_run
```

### Chế độ 2: Resume training (tiếp tục từ checkpoint)

```bash
# Resume từ last.pth (pod bị stop)
python train.py --config configs/config_c_0.5_0.5.yaml --seed 42 \
                --resume /workspace/checkpoints/config_c_seed42/last.pth

# restart.sh tự động làm việc này — xem Section 15.5
```

### Chế độ 3: Evaluate only (load model đã train, chạy XAI)

```bash
# Eval tất cả 3 datasets
python evaluate_xai.py --config configs/config_c_0.5_0.5.yaml \
                        --checkpoint /workspace/checkpoints/config_c_seed42/best.pth

# Eval 1 dataset cụ thể (để debug nhanh)
python evaluate_xai.py --config configs/config_c_0.5_0.5.yaml \
                        --checkpoint /workspace/checkpoints/config_c_seed42/best.pth \
                        --dataset busi        # busi | busbra | busuclm

# Eval với output dir tùy chọn
python evaluate_xai.py --config configs/config_c_0.5_0.5.yaml \
                        --checkpoint /workspace/checkpoints/config_c_seed42/best.pth \
                        --output /workspace/results/config_c_seed42/
```

### Chế độ 4: Train + Evaluate liên tiếp (dùng trong run_all.sh)

```bash
# Tự động: train xong → evaluate ngay với best.pth vừa tạo
python train.py --config configs/config_c_0.5_0.5.yaml --seed 42 --eval_after
```

> `--eval_after` flag: sau khi training loop kết thúc, `train.py` tự gọi `evaluate_xai.py`
> với `best.pth` vừa lưu. Không cần chạy 2 lệnh riêng.

---

### CLI args — `train.py`

| Arg | Type | Default | Mô tả |
|---|---|---|---|
| `--config` | str | bắt buộc | Path đến config yaml |
| `--seed` | int | `42` | Random seed |
| `--resume` | str | `None` | Path đến checkpoint để resume |
| `--eval_after` | flag | `False` | Chạy evaluate_xai sau khi train xong |
| `--fast_dev_run` | flag | `False` | FakeDataset, 2 epochs, CPU test |

### CLI args — `evaluate_model.py`

| Arg | Type | Default | Mô tả |
|---|---|---|---|
| `--config` | str | bắt buộc | Path đến config yaml |
| `--checkpoint` | str | bắt buộc | Path đến `.pth` file |
| `--dataset` | str | `busi_test` | `busi_test` \| `busbra` \| `busuclm` |
| `--output` | str | từ config | Dir lưu CSV metrics + PNG confusion matrix |
| `--model_name` | str | từ config name | Label dùng trong plot title và CSV |

**Output của `evaluate_model.py`:**
- `metrics.csv` — Acc, Precision, Recall, F1 (weighted + macro), AUC (OvR), Specificity per class
- `confusion_matrix.png` — heatmap 3×3 (Benign / Malignant / Normal), 600 dpi
- `classification_report.txt` — sklearn report đầy đủ per class

**Lưu ý implementation (PyTorch, 3-class):**
```python
# MTFaithXAI trả về (cls_logits, seg_mask) — chỉ lấy cls_logits
cls_logits, _ = model(images)
probs = torch.softmax(cls_logits, dim=1)   # [B, 3]
y_pred = probs.argmax(dim=1)

# Metrics
accuracy  = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='weighted')
recall    = recall_score(y_true, y_pred, average='weighted')
f1_w      = f1_score(y_true, y_pred, average='weighted')
f1_macro  = f1_score(y_true, y_pred, average='macro')   # unbiased
auc       = roc_auc_score(y_true, y_pred_prob, multi_class='ovr')

# Specificity per class từ confusion matrix
cm = confusion_matrix(y_true, y_pred)
for i in range(3):
    tn = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
    fp = cm[:, i].sum() - cm[i, i]
    specificity_i = tn / (tn + fp)

# KHÔNG dùng MAE/RMSE — labels là nominal, không phải ordinal
```

### CLI args — `evaluate_xai.py`

| Arg | Type | Default | Mô tả |
|---|---|---|---|
| `--config` | str | bắt buộc | Path đến config yaml |
| `--checkpoint` | str | bắt buộc | Path đến `.pth` file |
| `--dataset` | str | `all` | `all` \| `busi` \| `busbra` \| `busuclm` |
| `--output` | str | từ config | Dir để lưu CSV kết quả |

### CLI args — `ablation.py`

| Arg | Type | Default | Mô tả |
|---|---|---|---|
| `--ckpt_a` | str | bắt buộc | Checkpoint config A (single-task) |
| `--ckpt_b` | str | bắt buộc | Checkpoint config B (MT, no supervision) |
| `--ckpt_c` | str | bắt buộc | Checkpoint config C best (MT, with supervision) |
| `--ckpt_c_variants` | str[] | `None` | Checkpoints các λ variants để so sánh |
| `--config` | str | bắt buộc | Config yaml (dùng cho dataset + transform) |
| `--output` | str | `results/ablation/` | Dir lưu CSV + bảng so sánh |

`ablation.py` xuất 2 bảng:
- **Table 1** — A/B/C comparison: Acc, Dice, 5 XAI metrics (finding chính của paper)
- **Table 2** — λ sensitivity: C_0.5_0.5 vs C_0.3_0.3 vs C_0.7_0.3 vs C_0.3_0.7

---

### `scripts/run_all.sh` — Chạy toàn bộ experiments

```bash
#!/bin/bash
# run_all.sh — RunPod: train + eval + compare
# Usage:
#   bash scripts/run_all.sh --mode dev   (1 seed, ~1.8h, ~$1.5 — kiểm tra pipeline)
#   bash scripts/run_all.sh --mode full  (3 seeds, ~5.5h, ~$4  — kết quả paper)
set -e

# ── Parse args ────────────────────────────────────────────────────────────────
MODE="full"
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --mode) MODE="$2"; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
    shift
done

if [ "$MODE" = "dev" ]; then
    SEEDS=(42)
    echo "[run_all] MODE=dev — 1 seed, ~1.8h"
else
    SEEDS=(42 123 456)
    echo "[run_all] MODE=full — 3 seeds, ~5.5h"
fi

source /workspace/mt_faithxai/.venv/bin/activate
cd /workspace/mt_faithxai
mkdir -p /workspace/logs /workspace/results

CONFIGS=(
    "configs/config_a.yaml"
    "configs/config_b.yaml"
    "configs/config_c_0.5_0.5.yaml"
    "configs/config_c_0.3_0.3.yaml"
    "configs/config_c_0.7_0.3.yaml"
    "configs/config_c_0.3_0.7.yaml"
)

# ── Phase 1: Train all ────────────────────────────────────────────────────────
echo "[run_all] Phase 1: Training (mode=${MODE})..."
for CFG in "${CONFIGS[@]}"; do
    EXP=$(basename "$CFG" .yaml)
    for SEED in "${SEEDS[@]}"; do
        CKPT_DIR="/workspace/checkpoints/${EXP}_seed${SEED}"
        LAST="${CKPT_DIR}/last.pth"

        if [ -f "${CKPT_DIR}/best.pth" ]; then
            echo "[skip] ${EXP} seed=${SEED} — best.pth exists"
            continue
        fi

        RESUME_ARG=""
        if [ -f "$LAST" ]; then
            RESUME_ARG="--resume $LAST"
            echo "[resume] ${EXP} seed=${SEED}"
        else
            echo "[train] ${EXP} seed=${SEED}"
        fi

        python train.py --config "$CFG" --seed "$SEED" $RESUME_ARG \
            2>&1 | tee "/workspace/logs/train_${EXP}_seed${SEED}.log"
    done
done

# ── Phase 2: Evaluate XAI (tất cả configs × seeds) ───────────────────────────
echo "[run_all] Phase 2: XAI Evaluation..."
for CFG in "${CONFIGS[@]}"; do
    EXP=$(basename "$CFG" .yaml)
    for SEED in "${SEEDS[@]}"; do
        CKPT="/workspace/checkpoints/${EXP}_seed${SEED}/best.pth"
        if [ -f "$CKPT" ]; then
            python evaluate_xai.py \
                --config "$CFG" \
                --checkpoint "$CKPT" \
                --output "/workspace/results/${EXP}_seed${SEED}/" \
                2>&1 | tee "/workspace/logs/eval_${EXP}_seed${SEED}.log"
        fi
    done
done

# ── Phase 3: Model evaluation — classification metrics per config ─────────────
echo "[run_all] Phase 3: Model Evaluation (classification metrics)..."
for CFG in "${CONFIGS[@]}"; do
    EXP=$(basename "$CFG" .yaml)
    for SEED in "${SEEDS[@]}"; do
        CKPT="/workspace/checkpoints/${EXP}_seed${SEED}/best.pth"
        if [ -f "$CKPT" ]; then
            python evaluate_model.py \
                --config "$CFG" \
                --checkpoint "$CKPT" \
                --model_name "${EXP}_seed${SEED}" \
                --output "/workspace/results/${EXP}_seed${SEED}/" \
                2>&1 | tee "/workspace/logs/eval_model_${EXP}_seed${SEED}.log"
        fi
    done
done

# ── Phase 4: So sánh A/B/C + λ variants ──────────────────────────────────────
echo "[run_all] Phase 4: Ablation & Comparison..."
python ablation.py \
    --ckpt_a  /workspace/checkpoints/config_a_seed42/best.pth \
    --ckpt_b  /workspace/checkpoints/config_b_seed42/best.pth \
    --ckpt_c  /workspace/checkpoints/config_c_0.5_0.5_seed42/best.pth \
    --ckpt_c_variants \
        /workspace/checkpoints/config_c_0.3_0.3_seed42/best.pth \
        /workspace/checkpoints/config_c_0.7_0.3_seed42/best.pth \
        /workspace/checkpoints/config_c_0.3_0.7_seed42/best.pth \
    --config  configs/config_c_0.5_0.5.yaml \
    --output  /workspace/results/ablation/ \
    2>&1 | tee /workspace/logs/ablation.log

echo "[run_all] ✅ All done (mode=${MODE})."
git add /workspace/results/ && git commit -m "results: run_all mode=${MODE}" && git push origin main
```

> **Tính năng của `run_all.sh`:**
> - `--mode dev` (1 seed): kiểm tra pipeline, ~1.8h, ~$1.5
> - `--mode full` (3 seeds): kết quả paper cuối cùng, ~5.5h, ~$4
> - **Skip** nếu `best.pth` đã có → chạy lại an toàn
> - **Auto-resume** nếu `last.pth` tồn tại → pod bị ngắt vẫn tiếp tục
> - Phase 2 eval **tất cả configs** (không chỉ config_c) → so sánh đầy đủ
> - Phase 3 xuất cả Table 1 (A/B/C) lẫn Table 2 (λ sensitivity)

---

## 16. BẮT ĐẦU NGAY — Workflow Chi Tiết

### 16.1 Môi trường thực tế

```
┌─ LOCAL (Windows 11, CPU only) ─────────────────────────────────────────────┐
│  Python:     3.12  (py -3.12)                                               │
│  Venv:       mt_faithxai\.venv\   (Windows venv, KHÔNG commit)             │
│  Activate:   .\.venv\Scripts\activate                                       │
│  Repo root:  C:\Users\DANH Tran Cong\Desktop\workspace\mt_faithxai\        │
│  Data root:  C:\Users\DANH Tran Cong\Desktop\workspace\data\               │
│              ├── BUSBRA\              ← ✅ 1875 images + masks + bus_data.csv│
│              ├── Dataset_BUSI_with_GT\ ← ✅ benign/ malignant/ normal/      │
│              └── BUSUCLM\             ← ✅ bus_uclm_separated/ + BUS-UCLM/  │
│                                                                              │
│  Mục tiêu: viết code + chạy fast_dev_run (FakeDataset, CPU, ~30s)          │
│            + verify dataset thật với DEFAULT_ROOT trỏ vào workspace\data\  │
│  KHÔNG bao giờ train thật ở local (không có GPU)                           │
└────────────────────────────────────────────────────────────────────────────┘

┌─ RUNPOD (Ubuntu, RTX 4000 Ada, 20 GB VRAM) ────────────────────────────────┐
│  Python:     3.12  (python3.12)                                             │
│  Venv:       /workspace/mt_faithxai/.venv/   (Ubuntu venv)                 │
│  Activate:   source /workspace/mt_faithxai/.venv/bin/activate              │
│  Code:       /workspace/mt_faithxai/    ← git clone từ GitHub              │
│  Data:       /workspace/data/           ← download từ Google Drive         │
│              ├── Dataset_BUSI_with_GT/                                      │
│              ├── BUSBRA/                                                    │
│              └── BUSUCLM/                                                   │
│                                                                              │
│  Mục tiêu: train thật (Config A/B/C × 3 seeds), XAI eval, ablation        │
│  Chỉ bật pod khi code đã pass fast_dev_run trên local                      │
└────────────────────────────────────────────────────────────────────────────┘
```

### 16.2 Cấu trúc thư mục repo (tạo ngay hôm nay)

> **Lưu ý:** `data/` KHÔNG nằm trong repo. Data ở local tại `C:\Users\DANH Tran Cong\Desktop\workspace\data\`
> và trên pod tại `/workspace/data/`. Repo chỉ chứa code. Thêm `data/` vào `.gitignore`.

```
# Trên local Windows — workspace layout:
C:\Users\DANH Tran Cong\Desktop\workspace\
├── data\                              ← DATA ROOT (ngoài repo, không commit)
│   ├── BUSBRA\                        ← ✅ 1875 images + masks + bus_data.csv
│   ├── Dataset_BUSI_with_GT\          ← ✅ benign/ malignant/ normal/
│   └── BUSUCLM\                       ← ✅ bus_uclm_separated/ + BUS-UCLM raw/
│
└── mt_faithxai\                       ← GitHub repo root (flat structure)
    ├── data/                          ← flat package
    │   ├── __init__.py
    │   ├── fake_dataset.py            ← dùng cho fast_dev_run (FakeDataset)
    │   ├── busbra_dataset.py          ← label từ bus_data.csv cột Pathology
    │   ├── busi_dataset.py
    │   └── busuclm_dataset.py         ← images+masks từ raw/, label từ bus_uclm_separated/
    ├── models/
    │   ├── __init__.py
    │   ├── swin_encoder.py
    │   ├── seg_decoder.py
    │   └── mt_faithxai.py
    ├── losses/
    │   ├── __init__.py
    │   └── conditional_loss.py
    ├── xai/
    │   ├── __init__.py
    │   ├── gradcam_methods.py
    │   ├── shap_gradient.py
    │   ├── insertion_deletion_auc.py
    │   └── metrics.py
    ├── utils/
    │   ├── __init__.py
    │   ├── checkpoint.py              ← save/load epoch+optimizer+scheduler state
    │   ├── seed.py
    │   └── cloud_backup.py            ← WandB artifact upload/restore
    ├── configs/
    │   ├── config_a.yaml
    │   ├── config_b.yaml
    │   ├── config_c_0.3_0.3.yaml
    │   ├── config_c_0.5_0.5.yaml      ← default best
    │   ├── config_c_0.7_0.3.yaml
    │   └── config_c_0.3_0.7.yaml
    ├── scripts/                       ← RunPod scripts
    │   ├── setup.sh
    │   ├── restart.sh
    │   └── run_all.sh
    ├── train.py
    ├── evaluate_xai.py
    ├── ablation.py
    ├── requirements.txt               ← cho RunPod (CUDA)
    ├── requirements_local.txt         ← cho local Windows (CPU-only)
    ├── .env.example
    └── .gitignore
```

### 16.3 Nguyên tắc cốt lõi: fast_dev_run

Mọi code viết xong phải pass được lệnh này trên local CPU trước khi lên RunPod:

```bash
python train.py --config configs/config_c_0.5_0.5.yaml --seed 42 --fast_dev_run
```

`fast_dev_run` mode:
- Dùng `FakeDataset` (10 ảnh giả) — không cần data thật
- `epochs=2`, `batch_size=2`, `num_workers=0`
- Chạy trên CPU — xong trong ~30 giây
- Test toàn bộ pipeline: forward → loss → backward → checkpoint → XAI → metrics

Không bao giờ debug trực tiếp trên RunPod. Bug phát hiện trên pod → tắt pod → fix local → test fast_dev_run → mới bật pod lại.

### 16.4 Lịch làm việc chi tiết

---

#### NGÀY 1 — Khởi tạo repo & data module

**Mục tiêu:** Repo có cấu trúc đúng, đọc được BUSBRA local, FakeDataset hoạt động.

**Bước 1 — Tạo cấu trúc thư mục**

```bash
# Chạy từ mt_faithxai/
# Cấu trúc flat — các thư mục đã tồn tại trong repo, chỉ cần đảm bảo __init__.py có mặt
mkdir -p data models losses xai utils configs scripts
touch data/__init__.py models/__init__.py losses/__init__.py xai/__init__.py utils/__init__.py
```

**Bước 2 — `requirements_local.txt`** (cài trên máy Windows, không cần CUDA)

```txt
# requirements_local.txt — cho local CPU dev
torch==2.2.1+cpu          # CPU-only build
torchvision==0.17.1+cpu
timm==1.0.3
albumentations==1.4.3
Pillow==10.2.0
opencv-python==4.9.0.80
grad-cam==1.5.0
shap==0.45.0
torchmetrics==1.3.2
scikit-image==0.22.0
scikit-learn==1.4.1.post1
pyyaml==6.0.1
tqdm==4.66.2
numpy==1.26.4
pandas==2.2.1
matplotlib==3.8.3
# wandb, huggingface_hub — bỏ qua khi dev local
```

```powershell
# PowerShell — chạy từ mt_faithxai\
py -3.12 -m venv .venv
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\Activate.ps1

pip install -r requirements_local.txt `
  --index-url https://download.pytorch.org/whl/cpu `
  --extra-index-url https://pypi.org/simple

# Verify
python -c "import torch; print('torch', torch.__version__); import timm; print('timm', timm.__version__)"
```

**Bước 3 — `data/fake_dataset.py`**

```python
# data/fake_dataset.py
import torch
from torch.utils.data import Dataset

class FakeDataset(Dataset):
    """10 ảnh giả để test pipeline — không cần data thật, chạy trên CPU."""
    def __init__(self, n=10, num_classes=3, image_size=224):
        self.n = n
        self.num_classes = num_classes
        self.image_size = image_size

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        image = torch.randn(3, self.image_size, self.image_size)
        mask  = torch.zeros(self.image_size, self.image_size)
        # i % 3: 0=benign, 1=malignant, 2=normal
        label = i % self.num_classes
        return image, mask, torch.tensor(label, dtype=torch.long)
```

**Bước 4 — `data/busbra_dataset.py`** (đọc data local đã có)

```python
# data/busbra_dataset.py
import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ── Path mặc định trỏ đến data local Windows ──────────────────────────────
DEFAULT_ROOT = r"C:\Users\DANH Tran Cong\Desktop\workspace\data\BUSBRA"
# Local data KHÔNG nằm trong repo — nằm ở workspace\data\ cùng cấp với repo

# Khi lên RunPod, override bằng config yaml:
#   data.busbra_root: /workspace/data/BUSBRA

TRAIN_TRANSFORM = A.Compose([
    A.Resize(224, 224),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.2),
    A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ToTensorV2(),
], additional_targets={'mask': 'mask'})

EVAL_TRANSFORM = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ToTensorV2(),
], additional_targets={'mask': 'mask'})


class BUSBRADataset(Dataset):
    """
    BUS-BRA dataset — 1875 ảnh, 2 classes: benign / malignant.
    Dùng làm cross-dataset test set (không train).

    Cấu trúc thực tế:
        BUSBRA/
          Images/       ← bus_0001-l.png, bus_0001-r.png, ...
          Masks/        ← cùng tên file với Images/
          bus_data.csv  ← cột ID (= tên file không có .png) và Pathology (malignant/benign)
    """
    def __init__(self, root=DEFAULT_ROOT, mode='test', transform=None):
        self.root      = root
        self.mode      = mode
        self.transform = transform or EVAL_TRANSFORM
        self.samples   = self._load_samples()
        print(f"[BUSBRADataset] Loaded {len(self.samples)} images from {root}")

    def _load_samples(self):
        """Load label từ bus_data.csv cột Pathology — KHÔNG infer từ filename."""
        import pandas as pd
        csv_path  = os.path.join(self.root, 'bus_data.csv')
        img_dir   = os.path.join(self.root, 'Images')
        mask_dir  = os.path.join(self.root, 'Masks')

        df = pd.read_csv(csv_path)
        # Cột: ID, Case, Histology, Pathology, BIRADS, Device, Width, Height, Side, BBOX
        label_map = {'benign': 0, 'malignant': 1}

        samples = []
        for _, row in df.iterrows():
            fname     = row['ID'] + '.png'          # e.g. bus_0001-l.png
            img_full  = os.path.join(img_dir, fname)
            mask_full = os.path.join(mask_dir, fname)
            label     = label_map.get(row['Pathology'].strip().lower(), 0)
            if os.path.exists(img_full):
                samples.append({
                    'image': img_full,
                    'mask':  mask_full,
                    'label': label,
                    'fname': fname,
                })
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        image = np.array(Image.open(s['image']).convert('RGB'))
        mask  = np.array(Image.open(s['mask']).convert('L')) / 255.0 \
                if os.path.exists(s['mask']) else np.zeros((224, 224))
        mask  = (mask > 0.5).astype(np.float32)
        aug   = self.transform(image=image, mask=mask)
        return aug['image'], torch.tensor(aug['mask'], dtype=torch.float32), \
               torch.tensor(s['label'], dtype=torch.long)
```

**Smoke test ngày 1 — chạy trên Windows:**

```python
# test_day1.py — chạy từ mt_faithxai/
from data.fake_dataset import FakeDataset
from data.busbra_dataset import BUSBRADataset
from torch.utils.data import DataLoader

# Test FakeDataset
fake = FakeDataset(n=10)
img, mask, label = fake[0]
print(f"FakeDataset OK: image={img.shape}, mask={mask.shape}, label={label}")

# Test BUSBRADataset
busbra = BUSBRADataset()
print(f"BUSBRADataset OK: {len(busbra)} samples")
img, mask, label = busbra[0]
print(f"  Sample: image={img.shape}, mask={mask.shape}, label={label}")
```

```bash
python test_day1.py
# Expected output:
# FakeDataset OK: image=torch.Size([3, 224, 224]), mask=torch.Size([224, 224]), label=0
# [BUSBRADataset] Loaded 1875 images from ...BUSBRA
# BUSBRADataset OK: 1875 samples
#   Sample: image=torch.Size([3, 224, 224]), ...
```

✅ **Ngày 1 done** khi test_day1.py chạy không lỗi.

---

#### NGÀY 2 — Model + Loss

**Mục tiêu:** Model forward pass hoạt động, Loss không NaN với normal images.

**`models/swin_encoder.py`**

```python
# models/swin_encoder.py
import torch
import torch.nn as nn
import timm

class SwinEncoder(nn.Module):
    """
    Swin-T encoder, trả về 4 feature maps để dùng skip connections.
    Output shapes (batch=1, image=224x224):
        F1: [B, 96,  56, 56]
        F2: [B, 192, 28, 28]
        F3: [B, 384, 14, 14]
        F4: [B, 768,  7,  7]
    """
    def __init__(self, pretrained=True):
        super().__init__()
        self.model = timm.create_model(
            'swin_tiny_patch4_window7_224',
            pretrained=pretrained,
            features_only=True,   # trả về feature maps từng stage
        )

    def forward(self, x):
        features = self.model(x)  # list of 4 tensors
        # timm trả về [B, H, W, C] → chuyển sang [B, C, H, W]
        return [f.permute(0, 3, 1, 2).contiguous() for f in features]
```

**`models/seg_decoder.py`**

```python
# models/seg_decoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionGate(nn.Module):
    """Soft attention gate — lọc skip connection."""
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, 1), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.psi(F.relu(g1 + x1, inplace=True))
        return x * psi


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, use_attention=True):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.attn = AttentionGate(in_ch, skip_ch, out_ch // 2) if use_attention else nn.Identity()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x, skip):
        x = self.upsample(x)
        if isinstance(self.attn, AttentionGate):
            skip = self.attn(x, skip)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class SegDecoder(nn.Module):
    """
    4-block decoder với skip connections từ Swin-T encoder.
    Input:  F4 [B,768,7,7]  + F3 [B,384,14,14] + F2 [B,192,28,28] + F1 [B,96,56,56]
    Output: seg_map [B,1,224,224] (sigmoid applied)
    """
    def __init__(self, use_attention=True):
        super().__init__()
        # channels: [768, 384, 192, 96] → decode_channels: [384, 192, 96, 48]
        self.block1 = DecoderBlock(768, 384, 384, use_attention)
        self.block2 = DecoderBlock(384, 192, 192, use_attention)
        self.block3 = DecoderBlock(192,  96,  96, use_attention)
        # block4: upsample 56→112, no skip (encoder only has 4 stages)
        self.block4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(96, 48, 3, padding=1), nn.BatchNorm2d(48), nn.GELU(),
        )
        self.head   = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(48, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, features):
        F1, F2, F3, F4 = features  # F1=stage0, F4=stage3
        x = self.block1(F4, F3)
        x = self.block2(x,  F2)
        x = self.block3(x,  F1)
        x = self.block4(x)
        return self.head(x)   # [B, 1, 224, 224]
```

**`models/mt_faithxai.py`**

```python
# models/mt_faithxai.py
import torch
import torch.nn as nn
from .swin_encoder import SwinEncoder
from .seg_decoder import SegDecoder

class MTFaithXAI(nn.Module):
    """
    Multi-task model: classification + segmentation.
    forward() → (logits [B, num_classes], seg_map [B, 1, 224, 224])
    """
    def __init__(self, num_classes=3, pretrained=True, use_attention_gate=True):
        super().__init__()
        self.encoder = SwinEncoder(pretrained=pretrained)
        self.decoder = SegDecoder(use_attention=use_attention_gate)
        # Classification head dùng F4 (bottleneck)
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(768, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        features = self.encoder(x)        # [F1, F2, F3, F4]
        seg_map  = self.decoder(features) # [B, 1, 224, 224]
        logits   = self.cls_head(features[-1])  # [B, num_classes]
        return logits, seg_map
```

**`losses/conditional_loss.py`**

```python
# losses/conditional_loss.py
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
        self.cls_criterion = nn.CrossEntropyLoss(weight=weights)

    def forward(self, logits, seg_map, labels, masks):
        """
        logits:  [B, num_classes]
        seg_map: [B, 1, H, W]
        labels:  [B]  — 0=benign, 1=malignant, 2=normal
        masks:   [B, H, W]  — GT mask (zeros cho normal)
        """
        L_cls = self.cls_criterion(logits, labels)

        seg_map  = seg_map.squeeze(1)    # [B, H, W]
        masks    = masks.float()

        is_normal = (labels == 2)        # bool mask [B]

        L_seg = torch.zeros(len(labels), device=logits.device)

        # benign / malignant: Dice + BCE
        if (~is_normal).any():
            idx = ~is_normal
            d = dice_loss(seg_map[idx].unsqueeze(1), masks[idx].unsqueeze(1))
            b = F.binary_cross_entropy(seg_map[idx], masks[idx],
                                       reduction='none').mean(dim=(-2,-1))
            L_seg[idx] = self.lambda1 * d + self.lambda2 * b

        # normal: BCE với zero mask
        if is_normal.any():
            idx  = is_normal
            zero = torch.zeros_like(masks[idx])
            b    = F.binary_cross_entropy(seg_map[idx], zero,
                                          reduction='none').mean(dim=(-2,-1))
            L_seg[idx] = self.lambda2 * b

        return L_cls + L_seg.mean()
```

**Smoke test ngày 2:**

```python
# test_day2.py
import torch
from models.mt_faithxai import MTFaithXAI
from losses.conditional_loss import ConditionalLoss

# Test với pretrained=False để không download weights
model  = MTFaithXAI(num_classes=3, pretrained=False)
loss_fn = ConditionalLoss(lambda1=0.5, lambda2=0.5)

B = 2
images = torch.randn(B, 3, 224, 224)
labels = torch.tensor([0, 2])          # 1 benign, 1 normal
masks  = torch.zeros(B, 224, 224)
masks[0, 60:100, 60:100] = 1.0        # benign có mask

logits, seg_map = model(images)
print(f"logits:  {logits.shape}")      # [2, 3]
print(f"seg_map: {seg_map.shape}")     # [2, 1, 224, 224]

loss = loss_fn(logits, seg_map, labels, masks)
print(f"loss: {loss.item():.4f} (không NaN = OK)")
assert not torch.isnan(loss), "Loss is NaN!"
print("✅ Model + Loss OK")
```

```bash
python test_day2.py
# Expected: tất cả shapes đúng, loss không NaN
# Lần đầu chạy không có pretrained=True → nhanh hơn, không cần internet
```

✅ **Ngày 2 done** khi test_day2.py chạy không lỗi.

---

#### NGÀY 3 — XAI modules + train.py + fast_dev_run

**Mục tiêu:** `python train.py --fast_dev_run` chạy xong end-to-end không lỗi.

**`xai/metrics.py`**

```python
# xai/metrics.py
import torch
import numpy as np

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
```

**`xai/insertion_deletion_auc.py`**

```python
# xai/insertion_deletion_auc.py
import torch
import numpy as np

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
    import torch.nn.functional as F

    model.eval()
    H, W     = image.shape[-2], image.shape[-1]
    n_pixels = H * W

    # Flatten heatmap → sort pixels từ cao đến thấp
    heatmap_flat = heatmap.reshape(-1)
    sorted_idx   = torch.argsort(heatmap_flat, descending=True)

    # Baseline: Gaussian blurred image cho insertion
    kernel_size = 51
    padding     = kernel_size // 2
    channels    = image.shape[0]
    kernel_1d   = torch.exp(-torch.arange(-(kernel_size//2),
                             kernel_size//2+1, dtype=torch.float32)**2 / (2*15**2))
    kernel_1d  /= kernel_1d.sum()
    blur_kernel = kernel_1d.view(1,1,-1).expand(channels,-1,-1)

    img_np = image.cpu().numpy().copy()
    img_t  = image.to(device)
    baseline = img_t.clone()
    for c in range(channels):
        ch = img_t[c].unsqueeze(0).unsqueeze(0)   # [1,1,H,W]
        # Simple average blur as baseline
        baseline[c] = F.avg_pool2d(ch, 25, stride=1, padding=12).squeeze()

    steps = np.linspace(0, 1, n_steps)
    insertion_scores, deletion_scores = [], []

    with torch.no_grad():
        # Original prediction
        logits, _ = model(image.unsqueeze(0).to(device))
        pred_class = logits.argmax(dim=1).item()

        for frac in steps:
            n_mask = int(frac * n_pixels)
            mask   = torch.zeros(n_pixels, device=device)
            if n_mask > 0:
                mask[sorted_idx[:n_mask]] = 1.0
            mask = mask.reshape(1, 1, H, W).expand(1, channels, H, W)

            # Insertion: thêm dần pixels từ blurred → original
            ins_img = baseline.unsqueeze(0) * (1 - mask) + img_t.unsqueeze(0) * mask
            ins_logits, _ = model(ins_img)
            ins_score = torch.softmax(ins_logits, dim=1)[0, pred_class].item()
            insertion_scores.append(ins_score)

            # Deletion: xóa dần pixels từ original → blurred
            del_img = img_t.unsqueeze(0) * (1 - mask) + baseline.unsqueeze(0) * mask
            del_logits, _ = model(del_img)
            del_score = torch.softmax(del_logits, dim=1)[0, pred_class].item()
            deletion_scores.append(del_score)

    ins_auc = float(np.trapz(insertion_scores, steps))
    del_auc = float(np.trapz(deletion_scores, steps))
    return ins_auc, del_auc
```

**`train.py`** (phần quan trọng — fast_dev_run flag)

```python
# train.py
import argparse, os, yaml, torch
from torch.utils.data import DataLoader
from models.mt_faithxai import MTFaithXAI
from losses.conditional_loss import ConditionalLoss
from data.fake_dataset import FakeDataset

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config',       type=str, required=True)
    p.add_argument('--seed',         type=int, default=42)
    p.add_argument('--resume',       type=str, default=None)
    p.add_argument('--phase',        type=str, default='train',
                   choices=['train', 'eval_xai', 'eval_cross'])
    p.add_argument('--save_dir',     type=str, default=None)
    p.add_argument('--fast_dev_run', action='store_true',
                   help='Test pipeline với fake data trên CPU (~30 giây)')
    return p.parse_args()

def set_seed(seed):
    import random, numpy as np
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # ── fast_dev_run: override tất cả settings ──────────────────────────────
    if args.fast_dev_run:
        print("=" * 55)
        print("[fast_dev_run] FakeDataset | 2 epochs | CPU | no wandb")
        print("=" * 55)
        cfg['training']['epochs']     = 2
        cfg['training']['batch_size'] = 2
        cfg['data']['num_workers']    = 0
        device = torch.device('cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # ────────────────────────────────────────────────────────────────────────

    set_seed(args.seed)

    # Dataset
    if args.fast_dev_run:
        train_ds = val_ds = FakeDataset(n=10)
    else:
        # Import dataset thật (sẽ implement ngày 4)
        from data.busi_dataset import BUSIDataset
        train_ds = BUSIDataset(cfg['data']['train_path'], mode='train')
        val_ds   = BUSIDataset(cfg['data']['val_path'],   mode='val')

    train_loader = DataLoader(train_ds,
                              batch_size=cfg['training']['batch_size'],
                              num_workers=cfg['data'].get('num_workers', 0),
                              shuffle=True)
    val_loader   = DataLoader(val_ds,
                              batch_size=cfg['training']['batch_size'],
                              num_workers=cfg['data'].get('num_workers', 0))

    # Model (fast_dev_run không download pretrained weights)
    model = MTFaithXAI(
        num_classes       = cfg['model']['num_classes'],
        pretrained        = not args.fast_dev_run,
        use_attention_gate= cfg['model'].get('use_attention_gate', True),
    ).to(device)

    loss_fn   = ConditionalLoss(
        lambda1       = cfg['loss']['lambda1'],
        lambda2       = cfg['loss']['lambda2'],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=cfg['training']['lr'],
                                  weight_decay=cfg['training']['weight_decay'])

    # Training loop
    for epoch in range(cfg['training']['epochs']):
        model.train()
        for batch in train_loader:
            images, masks, labels = [b.to(device) for b in batch]
            optimizer.zero_grad()

            if cfg['training'].get('precision') == 'bf16' and device.type == 'cuda':
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    logits, seg_map = model(images)
                    loss = loss_fn(logits, seg_map, labels, masks)
            else:
                logits, seg_map = model(images)
                loss = loss_fn(logits, seg_map, labels, masks)

            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}/{cfg['training']['epochs']} — loss: {loss.item():.4f}")

    if args.fast_dev_run:
        print("\n✅ fast_dev_run PASSED — pipeline hoạt động đúng")
        print("   Có thể bật RunPod và chạy training thật.")
    else:
        # Lưu checkpoint (implement đầy đủ trong utils/checkpoint.py)
        save_dir = args.save_dir or cfg['checkpoint']['save_dir']
        os.makedirs(save_dir, exist_ok=True)
        torch.save({'epoch': cfg['training']['epochs'],
                    'model_state_dict': model.state_dict()},
                   os.path.join(save_dir, f"seed{args.seed}_last.pth"))
        print(f"Checkpoint saved to {save_dir}")

if __name__ == '__main__':
    main()
```

**Config mẫu `configs/config_c_0.5_0.5.yaml`** (tạo ngay):

```yaml
model:
  backbone: "swin_tiny_patch4_window7_224"
  pretrained: true
  num_classes: 3
  decoder_channels: [384, 192, 96, 48]
  use_attention_gate: true

training:
  epochs: 50
  batch_size: 32
  precision: "bf16"
  lr: 1e-4
  weight_decay: 1e-4
  scheduler: "cosine"
  t_max: 50
  eta_min: 1e-6
  early_stopping_patience: 10

loss:
  lambda1: 0.5
  lambda2: 0.5

data:
  image_size: 224
  busi_root:   "/workspace/data/Dataset_BUSI_with_GT"
  busbra_root: "/workspace/data/BUSBRA"
  busuclm_root: "/workspace/data/BUSUCLM"
  num_workers: 4
  pin_memory: true

checkpoint:
  save_dir: "/workspace/checkpoints/config_c_0.5_0.5"
  max_keep: 3
  backup_to_wandb: true

wandb:
  project: "mt_faithxai"
  entity: "<username>"
```

**Test cuối ngày 3 — THE critical test:**

```bash
python train.py --config configs/config_c_0.5_0.5.yaml --seed 42 --fast_dev_run
```

Expected output:
```
=======================================================
[fast_dev_run] FakeDataset | 2 epochs | CPU | no wandb
=======================================================
Epoch 1/2 — loss: 1.xxxx
Epoch 2/2 — loss: 1.xxxx

✅ fast_dev_run PASSED — pipeline hoạt động đúng
   Có thể bật RunPod và chạy training thật.
```

✅ **Ngày 3 done** khi lệnh trên chạy không lỗi.

---

#### NGÀY 4 — Viết busi_dataset.py + busuclm_dataset.py

**Mục tiêu:** 3 datasets đều load được — data đã có sẵn, chỉ cần viết code.

**Cấu trúc thực tế đã verify:**
```
data/Dataset_BUSI_with_GT/
  benign/      ← "benign (1).png", "benign (1)_mask.png", ...  (437 images, 454 masks*)
  malignant/   ← "malignant (1).png", "malignant (1)_mask.png", ... (210 images)
  normal/      ← "normal (1).png", "normal (1)_mask.png", ...  (266 images)
  * một số ảnh có 2 mask files → xử lý bằng cách lấy mask đầu tiên hoặc merge

data/BUSUCLM/
  bus_uclm_separated/
    benign/    ← 174 images (tên: ALWI_000.png, ...)  — KHÔNG có masks
    malign/    ← 90 images
    normal/    ← 419 images
  BUS-UCLM Breast ultrasound lesion segmentation dataset/
    BUS-UCLM Breast ultrasound lesion segmentation dataset/
      BUS-UCLM/
        images/  ← 683 images (cùng tên file)
        masks/   ← 683 masks
```

**`data/busi_dataset.py`:**
```python
# data/busi_dataset.py
import os, re
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split

DEFAULT_ROOT = r"C:\Users\DANH Tran Cong\Desktop\workspace\data\Dataset_BUSI_with_GT"
# Local data KHÔNG nằm trong repo — nằm ở workspace\data\ cùng cấp với repo
# RunPod override: data.busi_root: /workspace/data/Dataset_BUSI_with_GT

LABEL_MAP = {'benign': 0, 'malignant': 1, 'normal': 2}

def get_transforms(mode, image_size=224):
    if mode == 'train':
        return A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
            ToTensorV2(),
        ], additional_targets={'mask': 'mask'})
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ToTensorV2(),
    ], additional_targets={'mask': 'mask'})

class BUSIDataset(Dataset):
    """
    BUSI dataset — 780 lesion images + 266 normal.
    Tên file: "benign (1).png" / "benign (1)_mask.png"
    Một số ảnh có 2 mask files (e.g. _mask.png + _mask_1.png) → lấy mask đầu tiên.
    Split 70/10/20 stratified theo label, seed=42.
    """
    def __init__(self, root=DEFAULT_ROOT, mode='train', image_size=224, seed=42):
        self.root      = root
        self.mode      = mode
        self.transform = get_transforms(mode, image_size)
        all_samples    = self._collect_all()
        self.samples   = self._split(all_samples, mode, seed)
        print(f"[BUSIDataset] mode={mode} | {len(self.samples)} samples")

    def _collect_all(self):
        samples = []
        for cls_name, label in LABEL_MAP.items():
            cls_dir = os.path.join(self.root, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            all_files = sorted(os.listdir(cls_dir))
            # Lấy images (không phải mask files)
            images = [f for f in all_files
                      if f.endswith('.png') and '_mask' not in f]
            for img_fname in images:
                img_path  = os.path.join(cls_dir, img_fname)
                base      = img_fname.replace('.png', '')
                # Tìm mask đầu tiên khớp với base
                mask_fname = base + '_mask.png'
                mask_path  = os.path.join(cls_dir, mask_fname)
                if not os.path.exists(mask_path):
                    mask_path = None   # normal class thường không có mask
                samples.append({'image': img_path, 'mask': mask_path, 'label': label})
        return samples

    def _split(self, samples, mode, seed):
        labels = [s['label'] for s in samples]
        idx    = list(range(len(samples)))
        # 70% train, 10% val, 20% test
        tr_idx, tmp_idx = train_test_split(idx, test_size=0.30,
                                           stratify=labels, random_state=seed)
        tmp_labels = [labels[i] for i in tmp_idx]
        val_idx, te_idx = train_test_split(tmp_idx, test_size=0.667,
                                           stratify=tmp_labels, random_state=seed)
        split_map = {'train': tr_idx, 'val': val_idx, 'test': te_idx}
        return [samples[i] for i in split_map[mode]]

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        s     = self.samples[i]
        image = np.array(Image.open(s['image']).convert('RGB'))
        if s['mask'] and os.path.exists(s['mask']):
            mask = np.array(Image.open(s['mask']).convert('L')) / 255.0
            mask = (mask > 0.5).astype(np.float32)
        else:
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)
        aug = self.transform(image=image, mask=mask)
        return (aug['image'],
                torch.tensor(aug['mask'], dtype=torch.float32),
                torch.tensor(s['label'], dtype=torch.long))
```

**`data/busuclm_dataset.py`:**
```python
# data/busuclm_dataset.py
# Chiến lược:
#   - Label từ: bus_uclm_separated/{benign|malign|normal}/  (có class labels)
#   - Image + Mask từ: BUS-UCLM.../BUS-UCLM/images/ + masks/  (có masks)
#   - mode='eval_xai'  → chỉ 264 ảnh lesion (benign + malign)
#   - mode='eval_all'  → 683 ảnh

import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

DEFAULT_ROOT = r"C:\Users\DANH Tran Cong\Desktop\workspace\data\BUSUCLM"
# Local data KHÔNG nằm trong repo — nằm ở workspace\data\ cùng cấp với repo
# RunPod override: data.busuclm_root: /workspace/data/BUSUCLM
RAW_SUBDIR   = os.path.join(
    "BUS-UCLM Breast ultrasound lesion segmentation dataset",
    "BUS-UCLM Breast ultrasound lesion segmentation dataset",
    "BUS-UCLM"
)
SEP_SUBDIR   = "bus_uclm_separated"

LABEL_MAP = {'benign': 0, 'malign': 1, 'normal': 2}

EVAL_TRANSFORM = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ToTensorV2(),
], additional_targets={'mask': 'mask'})

class BUSUCLMDataset(Dataset):
    """
    BUS-UCLM — 683 ảnh tổng: 174 benign + 90 malign + 419 normal.
    mode='eval_xai' → 264 ảnh có lesion (dùng tính XAI faithfulness metrics)
    mode='eval_all' → 683 ảnh (dùng tính classification accuracy)
    """
    def __init__(self, root=DEFAULT_ROOT, mode='eval_xai', transform=None):
        self.root      = root
        self.mode      = mode
        self.transform = transform or EVAL_TRANSFORM
        self.samples   = self._load_samples()
        print(f"[BUSUCLMDataset] mode={mode} | {len(self.samples)} samples")

    def _load_samples(self):
        raw_img_dir  = os.path.join(self.root, RAW_SUBDIR, 'images')
        raw_mask_dir = os.path.join(self.root, RAW_SUBDIR, 'masks')
        sep_dir      = os.path.join(self.root, SEP_SUBDIR)

        # Xây label_map: {filename → label} từ bus_uclm_separated
        fname_to_label = {}
        for cls_name, lbl in LABEL_MAP.items():
            cls_dir = os.path.join(sep_dir, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            for f in os.listdir(cls_dir):
                if f.endswith('.png'):
                    fname_to_label[f] = lbl

        samples = []
        for fname, label in sorted(fname_to_label.items()):
            if self.mode == 'eval_xai' and label == 2:   # skip normal
                continue
            img_path  = os.path.join(raw_img_dir, fname)
            mask_path = os.path.join(raw_mask_dir, fname)
            if not os.path.exists(img_path):
                continue
            samples.append({
                'image': img_path,
                'mask':  mask_path if os.path.exists(mask_path) else None,
                'label': label,
                'fname': fname,
            })
        return samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        s     = self.samples[i]
        image = np.array(Image.open(s['image']).convert('RGB'))
        if s['mask']:
            mask = np.array(Image.open(s['mask']).convert('L')) / 255.0
            mask = (mask > 0.5).astype(np.float32)
        else:
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)
        aug = self.transform(image=image, mask=mask)
        return (aug['image'],
                torch.tensor(aug['mask'], dtype=torch.float32),
                torch.tensor(s['label'], dtype=torch.long))
```

Verify tất cả 3 datasets (data đã có sẵn, chạy ngay):
```bash
python -c "
from data.busi_dataset import BUSIDataset
from data.busbra_dataset import BUSBRADataset
from data.busuclm_dataset import BUSUCLMDataset

busi_tr  = BUSIDataset(mode='train')
busi_val = BUSIDataset(mode='val')
busi_te  = BUSIDataset(mode='test')
busbra   = BUSBRADataset()
busuclm  = BUSUCLMDataset(mode='eval_xai')
busuclm_all = BUSUCLMDataset(mode='eval_all')

print(f'BUSI train: {len(busi_tr)}  (expected ~546)')
print(f'BUSI val:   {len(busi_val)} (expected ~78)')
print(f'BUSI test:  {len(busi_te)}  (expected ~156)')
print(f'BUS-BRA:    {len(busbra)}   (expected 1875)')
print(f'BUS-UCLM lesion: {len(busuclm)}     (expected 264)')
print(f'BUS-UCLM all:    {len(busuclm_all)} (expected 683)')
"
```

✅ **Ngày 4 done** khi 6 con số đúng.

---

#### NGÀY 5–6 — RunPod Session 1 (Setup & Verify, ~1h, ~$0.70)

**Checklist trước khi bật pod:**
- [ ] `python train.py --fast_dev_run` pass ✅
- [ ] 3 datasets verify đúng số lượng ✅
- [ ] Code đã push lên GitHub ✅

**`scripts/setup.sh`** — chạy 1 lần khi bật pod mới:

```bash
#!/bin/bash
# setup.sh — RunPod (Ubuntu) only. Local KHÔNG chạy file này.
set -e

# 1. Clone / pull code
if [ ! -d /workspace/mt_faithxai ]; then
    git clone https://github.com/<username>/mt_faithxai.git /workspace/mt_faithxai
fi
cd /workspace/mt_faithxai
git pull origin main

# 2. Tạo venv Python 3.12 (nếu chưa có)
if [ ! -d .venv ]; then
    python3.12 -m venv .venv
fi
source .venv/bin/activate

# 3. Install dependencies (bao gồm gdown để download Google Drive)
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
pip install gdown --quiet

# 3. Download 3 datasets từ Google Drive
#    Folder: https://drive.google.com/drive/folders/1NE8fn6NJ7EcETOl3rjvEJbWVFV7Jv1b_
#    Cấu trúc Drive: datasets/
#                      ├── Dataset_BUSI_with_GT/
#                      ├── BUSBRA/
#                      └── BUSUCLM/
GDRIVE_FOLDER_ID="1NE8fn6NJ7EcETOl3rjvEJbWVFV7Jv1b_"
mkdir -p /workspace/data

if [ ! -d /workspace/data/Dataset_BUSI_with_GT ] || \
   [ ! -d /workspace/data/BUSBRA ] || \
   [ ! -d /workspace/data/BUSUCLM ]; then
    echo "[setup] Downloading datasets from Google Drive..."
    gdown --folder "https://drive.google.com/drive/folders/${GDRIVE_FOLDER_ID}" \
          -O /workspace/data/ --remaining-ok
    echo "[setup] Download done."
else
    echo "[setup] Datasets already exist, skipping download."
fi

# Verify
echo "[setup] Verifying datasets..."
python -c "
import os
checks = [
    ('/workspace/data/Dataset_BUSI_with_GT/benign',   'BUSI benign'),
    ('/workspace/data/BUSBRA/Images',                  'BUS-BRA images'),
    ('/workspace/data/BUSUCLM/bus_uclm_separated',    'BUS-UCLM separated'),
]
for path, name in checks:
    count = len(os.listdir(path)) if os.path.isdir(path) else 0
    status = '✅' if count > 0 else '❌'
    print(f'  {status} {name}: {count} files')
"

# 4. WandB login (cần WANDB_API_KEY trong env)
wandb login $WANDB_API_KEY --relogin

echo "[setup] ✅ Done. Pod ready."
```

> **Lưu ý:** `gdown --folder` yêu cầu folder Google Drive được set **"Anyone with the link"**. Nếu lần đầu gặp lỗi quota/permission, chạy `gdown --folder ... --fuzzy` hoặc download từng subfolder riêng bằng ID của từng folder con.

**Khi bật pod:**
```bash
# Trong pod terminal:
bash /workspace/mt_faithxai/scripts/setup.sh
source /workspace/mt_faithxai/.venv/bin/activate
cd /workspace/mt_faithxai
python train.py --config configs/config_c_0.5_0.5.yaml \
                --seed 42 --epochs 1            # 1-epoch dry-run với real data
```

Nếu không lỗi → **tắt pod ngay**.

---

#### NGÀY 7 — RunPod Session 2 (Bulk training, ~6h, ~$4)

```bash
cd /workspace/mt_faithxai
source .venv/bin/activate
bash scripts/run_all.sh 2>&1 | tee /workspace/logs/run_all.log
```

Để chạy tự động. Không cần ở máy tính theo dõi — WandB sẽ push metrics real-time.

Khi `run_all.sh` xong → tắt pod → pull results về local:
```bash
git pull origin main    # kết quả CSV đã được commit trong run_all.sh
```

---

### 16.5 Thứ tự viết code (dependency order)

```
[Ngày 1]
fake_dataset.py
busbra_dataset.py        ← đọc data local đã có
    └── test_day1.py ✅

[Ngày 2]
swin_encoder.py
seg_decoder.py
mt_faithxai.py
conditional_loss.py
    └── test_day2.py ✅

[Ngày 3]
metrics.py
insertion_deletion_auc.py
gradcam_methods.py       ← GradCAM, GradCAM++, Attention Rollout
shap_gradient.py         ← GradientExplainer
train.py                 ← với fast_dev_run flag
configs/*.yaml
    └── python train.py --fast_dev_run ✅  ← MILESTONE CHÍNH

[Ngày 4]
busi_dataset.py          ← sau khi download BUSI
busuclm_dataset.py       ← sau khi download BUSUCLM
evaluate_xai.py
ablation.py
scripts/run_all.sh
    └── verify 3 datasets ✅

[Ngày 5–6]  RunPod Session 1 (~$0.70)
    └── 1-epoch dry-run với real data ✅

[Ngày 7]  RunPod Session 2 (~$4)
    └── run_all.sh → kết quả đầy đủ ✅
```

---

### 16.6 .gitignore (thêm ngay hôm nay)

```gitignore
# Data — không commit
data/

# Checkpoints — nặng, dùng WandB/HF Hub
*.pth
*.pt
checkpoints/

# Kết quả — commit khi có kết quả cuối
# results/  ← bỏ comment này khi muốn commit CSV

# RunPod runtime
wandb/
logs/
__pycache__/
*.pyc
.env
*.egg-info/
dist/
```

---

*v11.1 — 2026-03-29. Cập nhật local root path: `C:\Users\DANH Tran Cong\Desktop\mt_faithxai\`. Đổi toàn bộ `xai-research` → `mt_faithxai`.*
*Fast Track target: submit BSPC tháng 6/2026.*


