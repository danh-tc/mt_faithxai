# MT-FaithXAI — TODO

> Tracking theo plan v13.0. Check khi hoàn thành toàn bộ mục tiêu của ngày đó.

---

## LOCAL (CPU — viết code + test)

- [x] **Ngày 1** — Khởi tạo repo & data module
  - Cấu trúc thư mục đúng, `__init__.py` đầy đủ
  - `FakeDataset` hoạt động
  - `BUSBRADataset` đọc được data tại `workspace\data\BUSBRA\`
  - `test_day1.py` pass ✔

- [x] **Ngày 2** — Model + Loss
  - `swin_encoder.py`, `seg_decoder.py`, `mt_faithxai.py` forward pass không lỗi
  - `ConditionalLoss` không NaN với normal images (zero mask)
  - `test_day2.py` pass ✔

- [x] **Ngày 3** — XAI modules + train.py + fast_dev_run
  - `metrics.py` (Dice, IoU, PG, EPG)
  - `insertion_deletion_auc.py`
  - `gradcam_methods.py`, `shap_gradient.py`
  - `train.py` với đầy đủ args: `--config`, `--seed`, `--resume`, `--eval_after`, `--fast_dev_run`
  - **MILESTONE:** `python train.py --config configs/config_c_0.5_0.5.yaml --seed 42 --fast_dev_run` pass ✔

- [x] **Ngày 4** — Dataset BUSI + BUS-UCLM + tất cả evaluation scripts
  - `busi_dataset.py`: BUSI train=~546, val=~78, test=~156
  - `busuclm_dataset.py`: eval_xai=264, eval_all=683
  - `evaluate_model.py` — Acc, Precision, Recall, F1 (weighted+macro), AUC, Specificity, CM 3×3
  - `evaluate_xai.py` — 5 methods × 5 XAI metrics
  - `ablation.py` — Table 1 (A/B/C) + Table 2 (λ variants)
  - `scripts/run_all.sh` với `--mode dev|full`
  - Verify 3 datasets: 6 con số đúng ✔

---

## RUNPOD — DEV MODE (1 seed, ~1.8h, ~$1.5)

- [x] **Ngày 5–6** — RunPod Session 1: Setup & Verify (~1h, ~$0.70)
  - `setup.sh` chạy thành công — 5/5 checks pass ✔
  - GPU: RTX 4000 Ada, 21 GB VRAM, BF16 OK ✔
  - Datasets: BUSI 546/78/156, BUS-BRA 1875, BUS-UCLM 683/264 ✔
  - 1-epoch real data GPU: train_loss=1.87, val_loss=1.51 ✔
  - `.venv` chuyển sang `/workspace/.venv` (persistent, 5.4 GB) ✔
  - **Bug fix:** `conditional_loss.py` — BF16 autocast + BCE ✔
  - **Bug fix:** configs `busuclm_root` → `/workspace/data` ✔
  - Tắt pod ngay sau khi verify ✔ (cần commit code trước)

- [x] **Ngày 7** — RunPod Session 2: Dev run (`--mode dev`, ~1.8h, ~$1.5)
  - `bash scripts/run_all.sh --mode dev` chạy xong ✔
  - Phase 1: 6 configs × seed=42 train thành công ✔
  - Phase 2: XAI eval 6 configs — có kết quả CSV ✔
  - Phase 3: `evaluate_model.py` 6 configs — metrics.csv + confusion_matrix.png ✔
  - Phase 4: `ablation.py` xuất Table 1 (A/B/C) + Table 2 (λ variants) ✔
  - Kiểm tra finding: C >> B > A (XAI faithfulness) — đúng hướng ✔
  - **Bug fix:** `shap_gradient.py` — shap 0.45 ndarray shape (1,C,H,W,num_classes) ✔
  - **Improvement:** `run_all.sh` — experiment naming (`--exp EXP_NAME`), results per `EXP_NAME/` ✔
  - **Improvement:** `train.py` + `run_all.sh` — per-epoch checkpoint + auto-resume ✔
  - **Improvement:** `train.py` — tqdm batch progress + timestamp `[HH:MM:SS]` ✔
  - Kết quả CSV + PNG cần commit lên GitHub (pending)

---

## RUNPOD — SESSION 3: Debug & Fix Training Pipeline (2026-04-03)

- [x] **Bug fix** — Class weights [1.0, 2.08, 3.29] cho BUSI imbalance
- [x] **Bug fix** — Gradient clipping max_norm=1.0 (gradient explosion)
- [x] **Bug fix** — Early stopping implement thật (patience=10)
- [x] **Bug fix** — matplotlib Agg backend (evaluate_model.py hang headless)
- [x] **Improve** — Best checkpoint lưu riêng `seed_best.pth`
- [x] **Improve** — Augmentation mạnh: +VFlip, Rotate, GaussNoise, ElasticTransform
- [x] **Improve** — Differential LR: encoder=1e-5, others=1e-4
- [x] **Improve** — Weight decay 1e-4 → 5e-4
- [x] **Improve** — Label smoothing 0.1
- [x] **Improve** — Cls head: 768→256→3 (bỏ layer 512)
- [x] **Improve** — LR warmup 5 epochs + scheduler state trong checkpoint
- [x] **Verify** — Config C seed=42: Acc=86.54%, AUC=94.74% ✔

---

## RUNPOD — SESSION 4: Train A/B/C + Quick Check (2026-04-04)

- [x] Train config_a seed=42 → Acc=85.26%, F1w=85.22%, AUC=94.76% ✔
- [x] Train config_b seed=42 → Acc=89.10%, F1w=89.13%, AUC=95.33% ✔
- [x] Train config_c_0.5_0.5 seed=42 → Acc=90.38%, F1w=90.44%, AUC=95.50% ✔
- [x] Quick XAI check BUSI (32 samples, skip_insdel, 4 methods) — finding B≈A<<C confirmed ✔
- [x] Cross-dataset acc check A/B/C × BUS-BRA + BUS-UCLM ✔
- [x] Cross-dataset XAI quick check C × BUS-BRA + BUS-UCLM (mask bug fix) ✔
- [x] Cross-dataset XAI quick check A/B × BUS-BRA + BUS-UCLM ✔
- [x] **Bug fix** — `evaluate_model.py` + `evaluate_xai.py`: BUS-BRA mask normal head (Plan #3 Option A) ✔
- [x] **Bug fix** — `busuclm_dataset.py`: normal image mask collision (17 samples) ✔
- [x] **Bug fix** — `busbra_dataset.py`: mask filename prefix `bus_` → `mask_` ✔
- [x] **Bug fix** — `gradcam_methods.py`: attention rollout hook `WindowAttention` → `attn_drop` ✔
- [x] **New** — `scripts/run_crossdataset.sh`: Phase 5 cross-dataset eval script ✔
- [x] **New** — `evaluate_xai.py`: per-sample progress log ✔

**Quick check findings (seed=42, 32 samples, no SHAP, no Ins-Del):**

| | BUSI Acc | BUS-BRA Acc | UCLM Acc |
|---|---|---|---|
| A | 0.853 | 0.698 | 0.518 |
| B | 0.891 | 0.703 | 0.625 |
| C | **0.904** | **0.707** | **0.663** |

| | BUSI Dice | BUS-BRA Dice | UCLM Dice |
|---|---|---|---|
| A | 0.000 | 0.000 | 0.000 |
| B | 0.119 | 0.148 | 0.049 |
| C | **0.638** | **0.734** | **0.470** |

→ **B≈A<<C replicate trên cả 3 datasets** — core finding confirmed ✔

---

## RUNPOD — FULL MODE (3 seeds, ~8h, ~$6)

### Stage 1 — Train 3 lambda configs còn lại + seeds 123/456 (~3.5h)
```bash
bash scripts/run_all.sh --mode full --phase train_eval --exp full_YYYYMMDD
```
- [ ] Train: c_0.3_0.3, c_0.3_0.7, c_0.7_0.3 × 3 seeds
- [ ] Seeds 123+456 cho A, B, C_0.5_0.5 (seed=42 skip tự động)
- [ ] Kiểm tra `classification_metrics.csv`: Config C ≥ 90% Acc, mean ± std hợp lý
- [ ] **Dừng lại verify** trước khi sang Stage 2

### Stage 2 — Full XAI BUSI (5 methods + Ins-Del, ~3h)
```bash
bash scripts/run_all.sh --mode full --phase xai --exp full_YYYYMMDD
```
- [ ] XAI full test set × 5 methods × 3 seeds (bao gồm SHAP + Ins-Del AUC)
- [ ] **Ablation Table 1** (A/B/C): classification + XAI mean ± std
- [ ] **Ablation Table 2** (lambda tuning): 4 variants C
- [ ] Kiểm tra finding B≈A<<C vẫn hold với full data

### Stage 3 — Cross-dataset full (~1.5h)
```bash
bash scripts/run_crossdataset.sh --mode full --exp cross_YYYYMMDD
```
- [ ] A/B/best-C × BUS-BRA + BUS-UCLM × 3 seeds
- [ ] Xác nhận: BUS-BRA Dice không drop quá nhiều so với BUSI
- [ ] Xác nhận: BUS-UCLM faithfulness vẫn > baseline methods

---

## WRITING (sau khi có kết quả full)

- [ ] Chọn best Config C từ Ablation Table 2 (lambda tuning)
- [ ] **Table 1** — Config A/B/C ablation: Acc, F1, AUC + Dice, IoU, PG, EPG, Ins-Del AUC (mean ± std)
- [ ] **Table 2** — Lambda tuning: 4 C variants so sánh
- [ ] **Table 3** — Benchmark 5 methods × 5 metrics trên best Config C
- [ ] **Table 4** — Cross-dataset: A/B/C × BUSI/BUS-BRA/BUS-UCLM
- [ ] **Table 5** — SOTA comparison: DNBCD, CMPB 2024, MTL-OCA, HyFormer-Net vs ours
- [ ] Tuần 8–10 — Draft paper (BSPC Fast Track)
- [ ] Submit tháng 6/2026
