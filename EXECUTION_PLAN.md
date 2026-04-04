# MT-FaithXAI — Master Execution Plan
> Version: 2.0 | Ngày: 2026-04-04
> Nguồn sự thật: **code** (không phải plan cũ). MT-FaithXAI-Plan.md giữ lại làm lịch sử.
> Plan này cover: competitive landscape, XAI method decisions, code changes, RunPod stages.

---

## 0. TẤT CẢ QUYẾT ĐỊNH ĐÃ CHỐT

| # | Vấn đề | Quyết định |
|---|---|---|
| 1 | Dataset | BUSI (train/test) + BUS-BRA + BUS-UCLM (cross-dataset) |
| 2 | Normal class | Option C — BCE only, zero mask, không Dice loss |
| 3 | BUS-BRA mismatch | Option A — mask normal head khi test (logits[:, :2]) |
| 4 | BUS-UCLM eval | Chỉ 264 ảnh có lesion (174 benign + 90 malignant) |
| 5 | Backbone | Swin-T (swin_tiny_patch4_window7_224, timm) |
| 6 | Hardware | RunPod RTX 4090, BF16 |
| 7 | XAI methods | **8 methods** — xem §2 |
| 8 | XAI metrics | **6 metrics** — Dice, IoU, PG, EPG, **Ins AUC**, **Del AUC** (tách riêng) |
| 9 | SHAP | **Dropped** — replaced by IG (axiomatic, phù hợp Swin-T hơn) |
| 10 | Ins-Del reporting | **2 số riêng**: Insertion AUC ↑ + Deletion AUC ↓ |
| 11 | Lambda tuning | **Giữ** — 4 variants × 3 seeds = sensitivity analysis, không phải magic number |
| 12 | Journal | BSPC #1 → CIBM #2 → ESWA #3 |
| 13 | Submit target | Fast Track, tháng 6/2026 |
| 14 | Paper framing | Benchmark-centric + Empirical Finding |

---

## 1. COMPETITIVE LANDSCAPE (cập nhật 2026-04-04)

### 1.1 Multi-task Breast Ultrasound

| Paper | Venue | Multi-task | XAI | Quant. XAI | Cross-dataset XAI |
|---|---|---|---|---|---|
| CMPB Dec 2024 | Q1 Published | ✅ | ❌ | ❌ | ❌ |
| MedIA Jan 2025 | Q1 Published | ✅ | ❌ | ❌ | ❌ |
| MTL-OCA (Lu et al.) | Frontiers Oncol Apr 2025 | ✅ | ❌ | ❌ | ❌ |
| HyFormer-Net | arXiv Nov 2025 (preprint) | ✅ | ⚠️ IoU only | ❌ 1 metric | ❌ Dice only |
| **MT-FaithXAI** | — | ✅ | ✅ | **✅ 6 metrics, 8 methods** | **✅ 3 datasets** |

### 1.2 XAI Benchmarking cho Transformer trong Medical Imaging

| Paper | Venue | Swin-T | GT-mask | Methods | GAP |
|---|---|---|---|---|---|
| Komorowski et al. | CVPRW XAI4CV 2023 | ❌ ViT only | ❌ | GradCAM, Rollout, Chefer | No GT-mask, no Swin-T |
| Kim & Ozbulak et al. | MICCAI 2024 Workshop | ❌ ViT | ❌ | Attention variants | No GT-mask |
| arXiv 2510.12021 | preprint 2025 | ✅ Swin | ❌ | GradCAM + Rollout | No GT-mask faithfulness |
| Sci. Reports 2025 | Published | ❌ CNNs only | ✅ | 6 methods | CNN only, natural images |
| "Seeing Isn't Always Believing" | arXiv Jan 2026 | ❌ ViT-B | ❌ | GradCAM | Lung CT only |
| **MT-FaithXAI** | — | **✅** | **✅** | **8 methods** | — |

### 1.3 GAP "vàng" — không paper nào làm đủ 4 điều sau

```
✅ 1. Multi-task Swin-T với segmentation supervision → faithful XAI by design
✅ 2. Benchmark ≥5 XAI methods với GT-mask-based faithfulness metrics (6 metrics)
✅ 3. Empirical proof: "supervision, not architecture = key ingredient" (A/B/C ablation)
✅ 4. Cross-dataset XAI faithfulness: BUSI → BUS-BRA + BUS-UCLM
```

**GAP bổ sung (phát hiện từ paper scan 2026-04-04):**
```
✅ 5. Chefer et al. CVPR 2021 chưa được validated trên Swin-T trong bất kỳ
       peer-reviewed medical imaging paper nào → quantifying failure = contribution
✅ 6. GMAR (Apr 2025) chưa được apply trong medical imaging
✅ 7. ScoreCAM chưa được benchmark trên Swin-T medical imaging
✅ 8. Attention Rollout failure trên Swin-T chưa được đo bằng faithfulness metrics
```

### 1.4 Related Work Sentences

**HyFormer-Net:**
> *"Concurrently, HyFormer-Net introduces a dual-branch CNN-Transformer for joint segmentation and classification with cross-dataset transfer measuring segmentation Dice under domain shift — a performance generalization question fundamentally distinct from our XAI faithfulness generalization focus."*

**"Seeing Isn't Always Believing" (arXiv 2601.12826):**
> *"Recent work demonstrates that GradCAM faithfulness degrades significantly on Vision Transformers due to non-local attention behavior, motivating supervision-based approaches that enforce localization during training."*

**Chefer et al. CVPR 2021:**
> *"The canonical transformer-specific XAI method of Chefer et al. employs gradient-weighted relevance propagation through attention layers. We show that this method, along with Attention Rollout and GMAR, produces unfaithful localizations on Swin-T breast ultrasound — establishing that method sophistication alone cannot overcome the absence of supervised localization."*

---

## 2. XAI METHODS — 8 methods (v2.0)

### 2.1 Method Table

| # | Method | Category | Swin-T fit | Status | Contribution value |
|---|---|---|---|---|---|
| 1 | **MT-FaithXAI (Ours)** | Faithful by design | ✅ native | ✅ done | PRIMARY |
| 2 | GradCAM | Gradient-CNN adapted | ⚠️ architectural mismatch | ✅ done | Standard baseline |
| 3 | GradCAM++ | Gradient-CNN improved | ⚠️ same | ✅ done | Standard baseline |
| 4 | Integrated Gradients (IG) | Axiomatic input-space | ✅ model-agnostic | ✅ done | Strong theoretical baseline |
| 5 | **Raw Attention** | Naive transformer | ✅ native | 🔲 implement | "Naive user" baseline |
| 6 | **ScoreCAM** | Perturbation-based | ✅ gradient-free | 🔲 implement | Novel for Swin-T medical |
| 7 | **Chefer et al. CVPR 2021** | Transformer-specific canonical | ⚠️ corner collapse on Swin-T | 🔲 implement | Most cited ViT XAI — showing failure = contribution |
| 8 | **GMAR (arXiv 2504.19414)** | Transformer-specific 2025 SOTA | ✅ designed for multi-head | 🔲 implement | Latest method, no medical paper yet |

> SHAP: dropped (Q1). Replaced by IG (faster, theoretically stronger for Swin-T).
> Attention Rollout cũ: removed (corner collapse không fixable simply → replace bằng Chefer + GMAR).

### 2.2 Narrative cho paper

> *"We benchmark 7 XAI baseline methods spanning: gradient-CNN adapted (GradCAM, GradCAM++), axiomatic input-space (IG), naive transformer attention (Raw Attention), perturbation-based (ScoreCAM), transformer-specific canonical (Chefer et al. CVPR 2021), and transformer-specific latest (GMAR, 2025). All 7 baselines underperform MT-FaithXAI across faithfulness metrics, confirming that segmentation supervision — not method sophistication — is the critical ingredient."*

### 2.3 Files cần tạo

| File | Method | Notes |
|---|---|---|
| `xai/raw_attention.py` | Raw Attention | 1 forward pass, mean over heads+blocks |
| `xai/scorecam.py` | ScoreCAM | Batch=32, hook stage 4 [B,768,7,7] |
| `xai/chefer_relevance.py` | Chefer et al. | Adapt unofficial Swin port |
| `xai/gmar.py` | GMAR | Per-head gradient weighting before rollout |

---

## 3. XAI METRICS — 6 metrics (v2.0)

| # | Metric | Formula | Scope | ↑/↓ |
|---|---|---|---|---|
| M1 | **Dice** | 2\|pred∩gt\| / (\|pred\|+\|gt\|) | Ours only | ↑ |
| M2 | **IoU** | \|pred∩gt\| / \|pred∪gt\| | Ours only | ↑ |
| M3 | **Pointing Game (PG)** | argmax(heatmap) ∈ gt\_mask | All methods | ↑ |
| M4 | **Energy PG (EPG)** | Σ\_{in\_mask} / Σ\_{all} | All methods | ↑ |
| M5 | **Insertion AUC** | AUC khi thêm dần pixels theo rank heatmap | All methods | ↑ |
| M6 | **Deletion AUC** | AUC khi xóa dần pixels theo rank heatmap | All methods | ↓ |

> Ins AUC ↑ = method tìm đúng pixels quan trọng. Del AUC ↓ = xóa chúng thì model mất tự tin.
> Paper summary metric (nếu cần 1 số): Ins AUC − Del AUC.
> Citation: Petsiuk et al., RISE, BMVC 2018.

---

## 4. TRẠNG THÁI HIỆN TẠI (code = source of truth, 2026-04-04)

### 4.1 Checkpoints

| Config | seed=42 | seed=304 | seed=1008 |
|---|---|---|---|
| config_a | ✅ | ✅ | ✅ |
| config_b | ✅ | ✅ | ✅ |
| config_c_0.3_0.3 | ✅ | ✅ | ✅ |
| config_c_0.5_0.5 | ✅ | ⬜ | ⬜ |
| config_c_0.7_0.3 | ⬜ | ⬜ | ⬜ |
| config_c_0.3_0.7 | ⬜ | ⬜ | ⬜ |

**Missing:** 7 training runs (c_0.5_0.5 × 2 seeds + c_0.7_0.3 × 3 + c_0.3_0.7 × 3)

### 4.2 XAI Kết quả đã có

| Dataset | Methods | Seeds | Ins/Del | Status |
|---|---|---|---|---|
| BUSI (A/B/C) | ours, gradcam, gradcam++, ig, attn_rollout | seed=42 | ✅ | Done (schema cũ) |
| BUS-BRA + UCLM (A/B/C) | ours, gradcam, gradcam++, ig, attn_rollout | seed=42, 10 samples | ❌ | Done nhưng NO Ins/Del |

> Tất cả results cũ cần **chạy lại** với schema mới (8 methods, split ins_auc/del_auc).

### 4.3 Kết quả đã confirmed (seed=42, BUSI test=156)

| Config | Acc | Dice (ours) | PG (ours) | Ins AUC (ours) | Del AUC (ours) |
|---|---|---|---|---|---|
| A (single-task) | 0.891 | 0.000 | 0.000 | ~0.14 | ~0.05 |
| B (MT, λ=0) | 0.897 | 0.110 | 0.071 | ~0.09 | ~0.12 |
| **C (MT, λ=0.5)** | **0.897** | **0.651** | **0.763** | **~0.18** | **~0.05** |

> B Del AUC > Ins AUC → seg_map unsupervised point sai, xóa "important" pixels → model còn tự tin → **confirms finding chính**

---

## 5. CODE CHANGES (local CPU, trước khi lên RunPod)

### 5.1 Implement 4 XAI methods mới

**`xai/raw_attention.py`**
```
- 1 forward pass với hook trên attn_drop của tất cả layers_3 blocks
- Lấy attention weights [B, heads, N, N]
- Mean over heads, mean over query tokens → [N] → reshape 7×7 → upsample [H,W]
- Không cần gradient
```

**`xai/scorecam.py`**
```
- Hook output của encoder stage 4 → feature maps [B, 768, 7, 7]
- Với mỗi batch 32 channels:
  - Upsample mỗi channel → [1, 1, H, W], normalize [0,1]
  - Mask = channel_map * image → forward pass → score cho pred_class
- Weighted sum: Σ score_c * channel_c → heatmap [H,W]
```

**`xai/chefer_relevance.py`**
```
- Adapt từ unofficial port (Giles-Billenness/Transformer-Explainability-SWIN)
- Hook attention + gradient qua tất cả WindowAttention blocks
- Relevance propagation với residual connections
- ⚠️ Expected: corner collapse → PG=0 → này là contribution (quantifying failure)
```

**`xai/gmar.py`**
```
- Reference: arXiv 2504.19414
- Hook attn_drop để lấy [B, heads, N, N] per block
- Backward để lấy gradient per head
- Per-head weighting: weight_h = mean(grad_h) → normalize
- Weighted rollout qua blocks
- Khác Attention Rollout cũ: weight từng head riêng thay vì mean over heads trước
```

### 5.2 Update `evaluate_xai.py`

```python
ALL_METHODS = [
    "ours", "gradcam", "gradcam++", "ig",
    "raw_attn", "scorecam", "chefer", "gmar"
]
# Default --methods (bỏ attn_rollout, bỏ shap):
default_methods = "ours,gradcam,gradcam++,ig,raw_attn,scorecam,chefer,gmar"

# Split ins_del → 2 columns:
ins_auc, del_auc = compute_insertion_deletion_auc(...)
# CSV output: ins_auc, del_auc (bỏ ins_del_auc)
```

### 5.3 Update `ablation.py`

```python
# Thay ins_del_auc → ins_auc, del_auc trong xai_cols của cả build_table1 + build_table2
```

### 5.4 Checklist code changes (không cần GPU)

- [ ] `xai/raw_attention.py` — implement
- [ ] `xai/scorecam.py` — implement
- [ ] `xai/chefer_relevance.py` — implement + test (expect failure = OK)
- [ ] `xai/gmar.py` — implement
- [ ] `evaluate_xai.py` — update ALL_METHODS, split ins_del, add 4 new methods
- [ ] `ablation.py` — update columns ins_auc, del_auc
- [ ] Smoke test với `FakeDataset` (không cần real data): verify output shape [H,W], no NaN
- [ ] Commit + push trước khi lên pod

---

## 6. RUNPOD RUN PLAN

> Hardware: RTX 4090, ~21 GB VRAM, BF16
> Cost: ~$0.74/h (estimate)

### STAGE 1 — Train missing configs (~2.5h, ~$1.9)

```bash
cd /workspace/mt_faithxai
bash scripts/run_all.sh --mode full --phase train_eval \
  --exp full_20260404 > /tmp/stage1.log 2>&1 &
tail -f /tmp/stage1.log
```

Script tự SKIP những checkpoint đã có. Sẽ train:
- `config_c_0.5_0.5` seed=304, 1008
- `config_c_0.7_0.3` seed=42, 304, 1008
- `config_c_0.3_0.7` seed=42, 304, 1008

**Ước tính:** 7 runs × ~18 min/run ≈ 2.1h

**Checklist:**
- [ ] 18 rows trong `classification_metrics.csv` (6 configs × 3 seeds)
- [ ] C variants: mean Acc ≥ 0.87, không drop >2% so với C_0.5_0.5
- [ ] Ablation Table 2 có thể generate (4 C configs × 3 seeds đủ)

**Go condition:** 18 rows, Acc stable → Stage 2

---

### STAGE 2 — XAI BUSI full (sau khi code changes deployed, ~5h, ~$3.7)

```bash
cd /workspace/mt_faithxai
git pull   # lấy code changes từ Stage 5.4

bash scripts/run_all.sh --mode full --phase xai \
  --exp full_20260404 \
  --methods "ours,gradcam,gradcam++,ig,raw_attn,scorecam,chefer,gmar" \
  > /tmp/stage2.log 2>&1 &
tail -f /tmp/stage2.log
```

**Ước tính per config per seed (156 ảnh BUSI test):**

| Phase | Time |
|---|---|
| ours + gradcam + gradcam++ + ig + raw_attn | ~5 min |
| scorecam (768 channels, batch 32) | ~3 min |
| chefer + gmar | ~4 min |
| Insertion/Deletion AUC (8 methods, batched 50 steps) | ~8 min |
| **Total per run** | **~20 min** |

**Tổng:** 6 configs × 3 seeds = 18 runs × 20 min = **6h**
> Có thể chạy song song 2 processes nếu VRAM cho phép → giảm xuống ~3h

**Checklist:**
- [ ] `xai_metrics.csv`: 18×8 = 144 rows (6 configs × 3 seeds × 8 methods)
- [ ] Không có NaN trong `ins_auc`, `del_auc`
- [ ] Chefer + GMAR PG thấp (expected) → không crash
- [ ] C `ours` Ins AUC > A `ours` Ins AUC
- [ ] B `ours` Del AUC > Ins AUC (B âm = unfaithful seg_map)
- [ ] ScoreCAM PG: C > A (pattern holds cross-method)
- [ ] Ablation Table 1 + 2 generate OK

**Go condition:** Pattern A≈B<<C holds ≥5/8 methods, không NaN → Stage 3

---

### STAGE 3 — Cross-dataset XAI (~3.5h, ~$2.6)

```bash
cd /workspace/mt_faithxai
bash scripts/run_crossdataset.sh --mode full \
  --exp cross_20260404 \
  --configs "config_a config_b config_c_0.5_0.5" \
  --methods "ours,gradcam,gradcam++,ig,raw_attn,chefer,gmar" \
  --max_samples_busbra 200 \
  > /tmp/stage3.log 2>&1 &
```

> ScoreCAM bỏ khỏi cross-dataset (quá chậm với 200+ ảnh) — note trong paper.
> BUS-BRA: 200 samples (statistically robust, tiết kiệm thời gian)
> BUS-UCLM: full 264 lesion images

**Ước tính per config per seed:**
- BUS-BRA 200 ảnh × ~15 min (no scorecam) = 15 min
- BUS-UCLM 264 ảnh × ~15 min = 20 min
- **Total per run:** ~35 min
- **Tổng:** 3 configs × 3 seeds = 9 runs × 35 min = **5.25h**

> Optimize: chạy BUS-BRA và BUS-UCLM song song nếu VRAM cho phép → ~2.5h

**Checklist:**
- [ ] BUS-BRA: 9 config×seed combinations (3×3)
- [ ] BUS-UCLM: 9 done
- [ ] C `ours` Dice BUS-BRA > 0.50, UCLM > 0.35
- [ ] Pattern A≈B<<C holds trên cả 2 cross-datasets
- [ ] Ins AUC C > A trên cross-datasets

**Go condition:** Pattern holds cross-dataset → data sufficient for paper

---

### TỔNG KẾT RUNPOD

| Stage | Nội dung | GPU Time | Chi phí |
|---|---|---|---|
| Prep | Code changes (local, no GPU) | 0 | $0 |
| 1 | Train 7 missing runs | ~2.5h | ~$1.9 |
| 2 | XAI BUSI full (18 runs × 8 methods) | ~5h | ~$3.7 |
| 3 | Cross-dataset XAI (9 runs × 2 datasets) | ~3.5h | ~$2.6 |
| **Tổng** | | **~11h** | **~$8.2** |

---

## 7. GO / NO-GO — Paper Data Sufficiency

| Điều kiện | Expected | Status |
|---|---|---|
| 18 rows classification | 6 configs × 3 seeds | ⬜ |
| Pattern A≈B<<C BUSI | Dice: 0 ≈ 0.11 << 0.65 | ✅ seed=42 confirmed |
| Pattern A≈B<<C cross-dataset | Hold BUS-BRA + UCLM | ✅ quick check confirmed |
| Chefer + GMAR thấp (expected failure) | PG thấp = contribution | ⬜ |
| ScoreCAM confirm pattern | Cross-method robustness | ⬜ |
| Ins AUC C > A > B | B âm, C > A | ✅ seed=42 confirmed |
| Lambda tuning C_0.5 ≈ best | Table 2 stable | ⬜ |
| Không NaN toàn bộ | All metrics valid | ⬜ |
| **DECISION** | | ⬜ **GO / NO-GO** |

---

## 8. PAPER TABLES — Schema

### Table 1 — Config A/B/C Ablation (main finding)
```
Rows: A | B | C (mean ± std over 3 seeds)
Cols: Acc | F1w | AUC | Dice | IoU | PG | EPG | Ins AUC | Del AUC
Dataset: BUSI test, method=ours
```

### Table 2 — Lambda Sensitivity (robustness proof)
```
Rows: C_0.3/0.3 | C_0.5/0.5 | C_0.7/0.3 | C_0.3/0.7 (mean ± std)
Cols: Acc | F1w | AUC | Dice | PG | Ins AUC | Del AUC
Purpose: Prove không phải magic number, λ∈[0.3,0.7] đều work
```

### Table 3 — XAI Method Benchmark (contribution #2)
```
Rows: 8 methods (ours | gradcam | gradcam++ | ig | raw_attn | scorecam | chefer | gmar)
Cols: PG | EPG | Ins AUC | Del AUC (+ Dice/IoU cho ours only)
Dataset: BUSI test, Config C best, mean ± std 3 seeds
```

### Table 4 — Cross-dataset Generalization (contribution #4)
```
Rows: A | B | C across BUSI | BUS-BRA | BUS-UCLM
Cols: Acc | Dice | PG | EPG | Ins AUC | Del AUC
method=ours, mean ± std 3 seeds
```

---

## 9. PAPER STRUCTURE

```
Title: "Faithful or Deceptive? Benchmarking XAI Faithfulness for Breast
        Ultrasound via Segmentation-Supervised Multi-Task Learning"

1. Introduction
   - Hook: XAI washing — high accuracy ≠ faithful explanations
   - Gap: No GT-mask XAI benchmark cho transformer-based breast US
   - Contributions: 4 (#1 empirical finding, #2 benchmark, #3 framework, #4 generalization)

2. Related Work
   2.1 Multi-task seg+cls (CMPB 2024, MedIA 2025, MTL-OCA 2025, HyFormer-Net)
   2.2 XAI methods cho transformers (GradCAM limitation, Chefer 2021, GMAR 2025)
   2.3 XAI benchmarking (Sci Reports 2025, Komorowski 2023, Kim & Ozbulak 2024,
       "Seeing Isn't Always Believing" 2026, arXiv 2510.12021)
   2.4 Gap analysis table

3. Methodology
   3.1 MT-FaithXAI (Swin-T + decoder + Attention Gate + Conditional Loss)
   3.2 XAI benchmark: 8 methods, 6 metrics
   3.3 Evaluation protocol (GT-mask, BUS-UCLM 264 lesion images)

4. Experiments
   4.1 Datasets: BUSI + BUS-BRA + BUS-UCLM
   4.2 Implementation details (AdamW, diff LR, BF16, augmentation, ...)
   4.3 Config A/B/C Ablation — Table 1 ← MAIN RESULT
   4.4 Lambda sensitivity — Table 2
   4.5 XAI Method Benchmark — Table 3
   4.6 Cross-dataset Generalization — Table 4
   4.7 SOTA comparison (classification + seg vs DNBCD, HyFormer-Net, MTL-OCA)
   4.8 Qualitative examples (heatmaps A vs B vs C + 8 methods side-by-side)

5. Discussion
   5.1 Why B ≈ A (architecture alone insufficient)
   5.2 Why Chefer + GMAR fail on Swin-T (shifted-window limitation)
   5.3 Practical implications

6. Conclusion
```

---

## 10. IMPLEMENTATION DETAILS (paper Section 4.2)

```
Backbone    : Swin-T (swin_tiny_patch4_window7_224, ImageNet-21k pretrained)
Optimizer   : AdamW
LR          : encoder=1e-5, decoder+cls_head=1e-4 (differential)
Scheduler   : LinearLR warmup (5 epochs, 0.1→1.0) → CosineAnnealingLR (45 epochs, η_min=1e-6)
Weight decay: 5e-4
Batch size  : 32
Precision   : BF16
Grad clip   : max_norm=1.0
Loss        : CE(label_smoothing=0.1, weights=[1.0,2.08,3.29]) + λ₁·Dice + λ₂·BCE
Augment     : Resize(224), HFlip(0.5), VFlip(0.2), Rotate(±15°,0.5),
              BrightnessContrast(0.4), GaussNoise(0.2), ElasticTransform(0.2)
Early stop  : patience=10 (val_loss)
Cls head    : AvgPool → 768→256→3 (BN, ReLU, Dropout=0.3)
Seeds       : 42, 304, 1008
```

---

## 11. RISK REGISTER

| Risk | Xác suất | Mitigation |
|---|---|---|
| HyFormer-Net accept journal trước submit | Trung bình | Fast Track, contribution #1 độc lập |
| Chefer + GMAR fail toàn bộ (expected) | Cao | Đây là contribution — quantifying failure |
| ScoreCAM quá chậm trên cross-dataset | Cao | Bỏ ScoreCAM khỏi cross-dataset eval, note trong paper |
| Lambda tuning C_0.7_0.3 hoặc C_0.3_0.7 beat C_0.5_0.5 nhiều | Thấp | Chọn best C, update Table 2 narrative |
| Paper mới 2026 đóng gap trước submit | Thấp | Monitor arXiv; fast track tháng 6/2026 |
| Ins AUC values thấp cho tất cả methods | Đang xảy ra | Pattern relative vẫn valid; thêm note về absolute scale |

---

## 12. KNOWN BUGS & STATUS

| Bug | Fix | Status |
|---|---|---|
| SHAP trong plan cũ → IG trong code | IG là official replacement | ✅ |
| attn_rollout PG=0 (corner collapse) | Replaced bằng Chefer + GMAR | 🔲 |
| ins_del_auc (1 số) → split 2 cols | evaluate_xai.py + ablation.py | 🔲 |
| ALL_METHODS thiếu 4 methods mới | Update evaluate_xai.py | 🔲 |
| BUS-BRA mask prefix `bus_` → `mask_` | Fixed | ✅ |
| BUS-UCLM normal mask collision | Fixed | ✅ |
| matplotlib headless hang | Agg backend | ✅ |
| BF16 + BCE NaN | Autocast disabled cho BCE | ✅ |
| Gradient explosion | max_norm=1.0 | ✅ |
| Class imbalance | weights=[1.0, 2.08, 3.29] | ✅ |

---

## 13. STORAGE MAP (RunPod)

```
/workspace/                      ← Network Volume (PERSISTENT)
  .venv/                         ← Python venv 5.4 GB
  data/
    Dataset_BUSI_with_GT/
    BUSBRA/
    BUSUCLM/
  mt_faithxai/                   ← Repo (git clone 1 lần)
    checkpoints/                 ← gitignored
      config_a/seed42_best.pth + seed42_last.pth
      config_b/...
      config_c_*/...
    results/                     ← gitignored
      full_20260404/             ← classification_metrics.csv, xai_metrics.csv
      cross_20260404/            ← cross-dataset results

/root/                           ← Overlay (EPHEMERAL — mất khi pod stop)
```

**Restart workflow:**
```bash
# Nếu repo còn: chỉ cần
cd /workspace/mt_faithxai && git pull

# Nếu repo mất:
git clone <repo-url> /workspace/mt_faithxai
cd /workspace/mt_faithxai && bash setup.sh
```
