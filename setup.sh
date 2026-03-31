#!/usr/bin/env bash
# setup.sh — RunPod Session 1: Verify env + Download data
# Usage: bash setup.sh
# Chạy từ: /root/mt_faithxai/

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="/workspace/.venv"
PYTHON="${VENV}/bin/python"
DATA_DIR="/workspace/data"
export HF_HUB_ENABLE_HF_TRANSFER=0

echo "============================================================"
echo " MT-FaithXAI — RunPod Setup"
echo " Project: ${PROJECT_ROOT}"
echo " Data:    ${DATA_DIR}"
echo "============================================================"

# ── 1. Verify / create venv ───────────────────────────────────
echo ""
echo "[1/5] Setting up virtual environment..."
if [[ ! -f "${PYTHON}" ]]; then
    echo "     venv not found — creating with Python 3.12..."
    python3.12 -m venv "${VENV}" --system-site-packages
    echo "     Installing PyTorch 2.11.0 + CUDA 12.8..."
    "${VENV}/bin/pip" install torch==2.11.0+cu128 torchvision==0.26.0+cu128 \
        --index-url https://download.pytorch.org/whl/cu128 -q
    echo "     Installing project requirements..."
    "${VENV}/bin/pip" install -r "${PROJECT_ROOT}/requirements.txt" -q
    echo "     Dependencies installed."
fi
echo "     Python: $(${PYTHON} --version)"
echo "     OK"

# ── 2. GPU + package check ────────────────────────────────────
echo ""
echo "[2/5] GPU + package verification..."
${PYTHON} - <<'PYEOF'
import torch, timm, albumentations, shap, wandb

print(f"     torch     : {torch.__version__}")
print(f"     CUDA      : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"     GPU       : {torch.cuda.get_device_name(0)}")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"     VRAM      : {vram_gb:.1f} GB")
    # BF16 test
    _ = torch.zeros(1, device='cuda', dtype=torch.bfloat16)
    print(f"     BF16      : OK")
print(f"     timm      : {timm.__version__}")
print(f"     shap      : {shap.__version__}")
PYEOF

# ── 3. Model forward pass sanity check ───────────────────────
echo ""
echo "[3/5] Model forward pass (224×224 random input)..."
cd "${PROJECT_ROOT}"
${PYTHON} - <<'PYEOF'
import sys
sys.path.insert(0, '.')
import torch
from models.mt_faithxai import MTFaithXAI
from losses.conditional_loss import ConditionalLoss

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = MTFaithXAI(num_classes=3, pretrained=False).to(device)
loss_fn = ConditionalLoss(lambda1=0.5, lambda2=0.5).to(device)

x      = torch.rand(2, 3, 224, 224, device=device)
masks  = torch.rand(2, 224, 224, device=device)
labels = torch.tensor([0, 2], device=device)

with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=(device.type=='cuda')):
    logits, seg_map = model(x)
    loss = loss_fn(logits, seg_map, labels, masks)

assert logits.shape  == (2, 3),         f"logits shape wrong: {logits.shape}"
assert seg_map.shape == (2, 1, 224, 224), f"seg_map shape wrong: {seg_map.shape}"
assert not torch.isnan(loss),           "Loss is NaN!"
print(f"     logits  : {tuple(logits.shape)}")
print(f"     seg_map : {tuple(seg_map.shape)}")
print(f"     loss    : {loss.item():.4f}  (no NaN)")
print(f"     OK")
PYEOF

# ── 4. Download datasets ──────────────────────────────────────
echo ""
echo "[4/5] Downloading datasets to ${DATA_DIR}..."
mkdir -p "${DATA_DIR}"

# ─────────────────────────────────────────────────────────────
# TODO: điền Google Drive file IDs vào đây
# Cách lấy ID: mở Google Drive → Share → Copy link → lấy phần sau /d/ hoặc id=
# Ví dụ: https://drive.google.com/file/d/THIS_IS_THE_ID/view
#
BUSI_FILE_ID="1_4FJ-fBA0OJP30bbOg6TEsfh-AYUTl1q"      # BUSI.zip
BUSBRA_FILE_ID="1Wqp6r8z4GnYzmwzOZpmlBYog9H4G2Vob"   # BUSBRA.zip
BUSUCLM_FILE_ID="1wluwUfaOpwaLw2D_3MDR6Vx2ny4oCYJK"  # BUSUCLM.zip
# ─────────────────────────────────────────────────────────────

GDOWN="${VENV}/bin/gdown"

download_and_extract() {
    local file_id="$1"
    local zip_name="$2"
    local target_dir="$3"
    local zip_path="${DATA_DIR}/${zip_name}"
    local tmp_dir="${DATA_DIR}/.tmp_extract_$$"

    if [[ "${file_id}" == REPLACE_* ]]; then
        echo "     SKIP: ${zip_name} — file ID not set (edit setup.sh)"
        return
    fi

    if [[ -d "${target_dir}" ]]; then
        echo "     SKIP: ${target_dir} already exists"
        return
    fi

    echo "     Downloading ${zip_name}..."
    "${GDOWN}" --id "${file_id}" -O "${zip_path}"
    echo "     Extracting ${zip_name}..."
    mkdir -p "${tmp_dir}"
    unzip -q "${zip_path}" -d "${tmp_dir}"
    rm -f "${zip_path}"

    # Flatten: if zip extracted to a single subfolder, use that as the result
    local entries=( "${tmp_dir}"/* )
    if [[ ${#entries[@]} -eq 1 && -d "${entries[0]}" ]]; then
        mv "${entries[0]}" "${target_dir}"
    else
        mkdir -p "${target_dir}"
        mv "${tmp_dir}"/* "${target_dir}/"
    fi
    rm -rf "${tmp_dir}"
    echo "     Done: ${target_dir}"
}

download_and_extract "${BUSI_FILE_ID}"    "BUSI.zip"    "${DATA_DIR}/Dataset_BUSI_with_GT"
download_and_extract "${BUSBRA_FILE_ID}"  "BUSBRA.zip"  "${DATA_DIR}/BUSBRA"
download_and_extract "${BUSUCLM_FILE_ID}" "BUSUCLM.zip" "${DATA_DIR}/BUSUCLM"

# ── 5. Verify dataset counts ─────────────────────────────────
echo ""
echo "[5/5] Verifying dataset sizes..."
cd "${PROJECT_ROOT}"
${PYTHON} - <<PYEOF
import sys
sys.path.insert(0, '.')

results = {}

# BUSI
try:
    from data.busi_dataset import BUSIDataset
    train = BUSIDataset('/workspace/data/Dataset_BUSI_with_GT', mode='train')
    val   = BUSIDataset('/workspace/data/Dataset_BUSI_with_GT', mode='val')
    test  = BUSIDataset('/workspace/data/Dataset_BUSI_with_GT', mode='test')
    ok = (len(train)==546 and len(val)==78 and len(test)==156)
    print(f"     BUSI   train={len(train)} val={len(val)} test={len(test)}  {'OK' if ok else 'MISMATCH (expected 546/78/156)'}")
    results['busi'] = ok
except Exception as e:
    print(f"     BUSI   SKIP (no data): {e}")
    results['busi'] = None

# BUS-BRA
try:
    from data.busbra_dataset import BUSBRADataset
    ds = BUSBRADataset('/workspace/data/BUSBRA')
    ok = (len(ds)==1875)
    print(f"     BUS-BRA total={len(ds)}  {'OK' if ok else 'MISMATCH (expected 1875)'}")
    results['busbra'] = ok
except Exception as e:
    print(f"     BUS-BRA SKIP (no data): {e}")
    results['busbra'] = None

# BUS-UCLM
try:
    from data.busuclm_dataset import BUSUCLMDataset
    all_ds  = BUSUCLMDataset('/workspace/data/BUSUCLM', mode='eval_all')
    xai_ds  = BUSUCLMDataset('/workspace/data/BUSUCLM', mode='eval_xai')
    ok = (len(all_ds)==683 and len(xai_ds)==264)
    print(f"     BUS-UCLM all={len(all_ds)} lesion_only={len(xai_ds)}  {'OK' if ok else 'MISMATCH (expected 683/264)'}")
    results['busuclm'] = ok
except Exception as e:
    print(f"     BUS-UCLM SKIP (no data): {e}")
    results['busuclm'] = None

skipped = [k for k,v in results.items() if v is None]
failed  = [k for k,v in results.items() if v is False]
if skipped:
    print(f"\n     INFO: {skipped} skipped — fill Drive IDs in setup.sh then re-run")
if failed:
    print(f"\n     FAIL: {failed} count mismatch — check dataset structure")
    sys.exit(1)
if not skipped and not failed:
    print("\n     All datasets verified OK!")
PYEOF

echo ""
echo "============================================================"
echo " Setup complete."
echo " Next: bash scripts/run_all.sh --mode dev"
echo "============================================================"
