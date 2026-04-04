#!/usr/bin/env bash
# Quick evaluate + XAI sanity check cho 3 configs đã train xong
# Usage: bash scripts/quick_check_3configs.sh
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/workspace/.venv/bin/python}"
CKPT_ROOT="/workspace/checkpoints"
EXP_NAME="quick_check_$(date +%Y%m%d_%H%M%S)"
RESULTS_DIR="${PROJECT_ROOT}/results/${EXP_NAME}"
mkdir -p "${RESULTS_DIR}"

CLS_CSV="${RESULTS_DIR}/classification_metrics.csv"
XAI_CSV="${RESULTS_DIR}/xai_metrics.csv"

CONFIGS=("config_a" "config_b" "config_c_0.5_0.5")
SEED=42
MAX_SAMPLES=32   # quick mode
BG_SIZE=4
INSDEL_STEPS=20

echo "════════════════════════════════════════════════════════"
echo " Quick Check — evaluate + XAI (3 trained configs)"
echo " exp_name : ${EXP_NAME}"
echo " results  : ${RESULTS_DIR}"
echo " max_samples: ${MAX_SAMPLES} | insdel_steps: ${INSDEL_STEPS}"
echo "════════════════════════════════════════════════════════"

n=${#CONFIGS[@]}
i=0
for cfg in "${CONFIGS[@]}"; do
  i=$((i+1))
  config_path="configs/${cfg}.yaml"
  ckpt_path="${CKPT_ROOT}/${cfg}/seed${SEED}_best.pth"

  echo ""
  echo "──────────────────────────────────────────────────────"
  echo " [${i}/${n}] ${cfg}"
  echo "──────────────────────────────────────────────────────"

  if [[ ! -f "${ckpt_path}" ]]; then
    echo " ✗ SKIP: checkpoint not found at ${ckpt_path}"
    continue
  fi

  # ── evaluate_model ───────────────────────────────────────
  echo " → evaluate_model (classification metrics)..."
  "${PYTHON_BIN}" evaluate_model.py \
    --config  "${config_path}" \
    --checkpoint "${ckpt_path}" \
    --config_name "${cfg}" \
    --seed "${SEED}" \
    --dataset busi \
    --split test \
    --output_csv "${CLS_CSV}" \
    --cm_png "${RESULTS_DIR}/confusion_matrix_${cfg}.png"

  # ── evaluate_xai (skip insdel for speed) ─────────────────
  echo " → evaluate_xai (skip_insdel, max_samples=${MAX_SAMPLES})..."
  "${PYTHON_BIN}" evaluate_xai.py \
    --config  "${config_path}" \
    --checkpoint "${ckpt_path}" \
    --config_name "${cfg}" \
    --seed "${SEED}" \
    --dataset busi \
    --split test \
    --methods "ours,gradcam,gradcam++,shap,attn_rollout" \
    --max_samples "${MAX_SAMPLES}" \
    --background_size "${BG_SIZE}" \
    --insdel_steps "${INSDEL_STEPS}" \
    --skip_insdel \
    --output_csv "${XAI_CSV}"

done

echo ""
echo "════════════════════════════════════════════════════════"
echo " DONE"
echo " CLS  → ${CLS_CSV}"
echo " XAI  → ${XAI_CSV}"
echo "════════════════════════════════════════════════════════"
