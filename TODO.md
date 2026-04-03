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

## RUNPOD — FULL MODE (3 seeds, ~5.5h, ~$4)

- [ ] **Ngày 8** — RunPod Session 3: Full run (`--mode full`, ~5.5h, ~$4)
  - **Bước 1** — Train + classification only (~3.5h):
    - `bash scripts/run_all.sh --mode full --phase train_eval --exp full_YYYYMMDD`
    - 6 configs × seeds 123+456 train thành công (seed=42 skip tự động)
    - Kiểm tra `classification_metrics.csv`: Config C ≥ 88% Acc
    - Nếu accuracy không đạt → debug trước, không chạy tiếp
  - **Bước 2** — XAI eval (chỉ khi accuracy OK, ~2h):
    - `bash scripts/run_all.sh --mode full --phase xai --exp full_YYYYMMDD` (cùng `--exp`)
    - XAI eval toàn bộ — mean ± std trên 3 seeds
    - Ablation Table 1 (A/B/C) + Table 2 (λ variants) với mean ± std
  - Pull results về local ✔

---

## WRITING (sau khi có kết quả)

- [ ] **Table A** — Classification comparison: Config A vs B vs C vs C-variants (Acc, P, R, F1, AUC, Specificity)
- [ ] **Table B** — XAI faithfulness benchmark: 5 methods × 5 metrics
- [ ] **Table C** — SOTA comparison: so sánh với DNBCD, CMPB 2024, MTL-OCA, HyFormer-Net
- [ ] Điền số liệu thực tế vào 3 bảng sau khi có kết quả full run
- [ ] Tuần 8–10 — Draft paper
- [ ] Submit BSPC (Fast Track, tháng 6/2026)
