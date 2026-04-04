#!/usr/bin/env bash
# Phase 5: Cross-dataset eval — evaluate_model + evaluate_xai trên BUS-BRA + BUS-UCLM
# Chạy sau khi có kết quả ablation và xác định best Config C
#
# Usage:
#   bash scripts/run_crossdataset.sh --mode dev|full [--exp EXP_NAME] [--configs "config_a config_b config_c_0.5_0.5"]
#
# mode=dev    : max_samples=10,  seed=42, skip_insdel  — pipeline verify (~5 min)
# mode=verify : max_samples=300, seed=42, full insdel  — dry-run quality check (~1.2h)
# mode=full   : max_samples=300, seeds=42+304+1008     — final results (~3.5h)
set -euo pipefail

MODE="dev"
EXP_NAME="${EXP_NAME:-}"
CONFIGS_ARG=""

i=1
while [[ $i -le $# ]]; do
  case "${!i}" in
    --mode)    j=$((i+1)); MODE="${!j}";        i=$((i+2)) ;;
    --exp)     j=$((i+1)); EXP_NAME="${!j}";    i=$((i+2)) ;;
    --configs) j=$((i+1)); CONFIGS_ARG="${!j}"; i=$((i+2)) ;;
    *)         i=$((i+1)) ;;
  esac
done

if [[ "${MODE}" != "dev" && "${MODE}" != "full" ]]; then
  echo "Usage: bash scripts/run_crossdataset.sh --mode dev|full [--exp EXP_NAME] [--configs \"config_a config_b config_c_0.5_0.5\"]"
  exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/workspace/.venv/bin/python}"
CKPT_ROOT="${CKPT_ROOT:-/workspace/checkpoints}"

if [[ -z "${EXP_NAME}" ]]; then
  EXP_NAME="crossdata_${MODE}_$(date +%Y%m%d_%H%M%S)"
fi

RESULTS_DIR="${PROJECT_ROOT}/results/${EXP_NAME}"
mkdir -p "${RESULTS_DIR}"

CLS_CSV="${RESULTS_DIR}/classification_metrics.csv"
XAI_CSV="${RESULTS_DIR}/xai_metrics.csv"

# Default configs: A + B + best C
if [[ -n "${CONFIGS_ARG}" ]]; then
  read -ra CONFIGS <<< "${CONFIGS_ARG}"
else
  CONFIGS=("config_a" "config_b" "config_c_0.5_0.5")
fi

if [[ "${MODE}" == "dev" ]]; then
  SEEDS=(42)
  MAX_SAMPLES=10
  INSDEL_STEPS=20
  BG_SIZE=4
  SKIP_INSDEL="--skip_insdel"
  METHODS="ours,gradcam,gradcam++,ig,attn_rollout"
elif [[ "${MODE}" == "verify" ]]; then
  SEEDS=(42)
  MAX_SAMPLES=300
  INSDEL_STEPS=50
  BG_SIZE=8
  SKIP_INSDEL=""
  METHODS="ours,gradcam,gradcam++,ig,attn_rollout"
else  # full
  SEEDS=(42 304 1008)
  MAX_SAMPLES=300
  INSDEL_STEPS=50
  BG_SIZE=8
  SKIP_INSDEL=""
  METHODS="ours,gradcam,gradcam++,ig,attn_rollout"
fi

N_CONFIGS=${#CONFIGS[@]}

echo "════════════════════════════════════════════════════════"
echo " MT-FaithXAI — run_crossdataset.sh (Phase 5)"
echo " mode     : ${MODE}"
echo " exp_name : ${EXP_NAME}"
echo " configs  : ${CONFIGS[*]}"
echo " seeds    : ${SEEDS[*]}"
echo " results  : ${RESULTS_DIR}"
echo "════════════════════════════════════════════════════════"

cfg_idx=0
for cfg in "${CONFIGS[@]}"; do
  cfg_idx=$((cfg_idx+1))
  config_path="configs/${cfg}.yaml"

  for seed in "${SEEDS[@]}"; do
    ckpt_path="${CKPT_ROOT}/${cfg}/seed${seed}_best.pth"

    echo ""
    echo "──────────────────────────────────────────────────────"
    echo " [${cfg_idx}/${N_CONFIGS}] config=${cfg}  seed=${seed}"
    echo "──────────────────────────────────────────────────────"

    if [[ ! -f "${ckpt_path}" ]]; then
      echo " ✗ SKIP: checkpoint not found at ${ckpt_path}"
      continue
    fi

    # ── BUS-BRA: classification ───────────────────────────────
    echo " → evaluate_model (BUS-BRA)..."
    "${PYTHON_BIN}" evaluate_model.py \
      --config  "${config_path}" \
      --checkpoint "${ckpt_path}" \
      --config_name "${cfg}" \
      --seed "${seed}" \
      --dataset busbra \
      --output_csv "${CLS_CSV}" \
      --cm_png "${RESULTS_DIR}/cm_${cfg}_seed${seed}_busbra.png"

    # ── BUS-UCLM: classification (eval_all = 683 ảnh) ─────────
    echo " → evaluate_model (BUS-UCLM, eval_all)..."
    "${PYTHON_BIN}" evaluate_model.py \
      --config  "${config_path}" \
      --checkpoint "${ckpt_path}" \
      --config_name "${cfg}" \
      --seed "${seed}" \
      --dataset busuclm \
      --busuclm_mode eval_all \
      --output_csv "${CLS_CSV}" \
      --cm_png "${RESULTS_DIR}/cm_${cfg}_seed${seed}_busuclm.png"

    # ── BUS-BRA: XAI ─────────────────────────────────────────
    echo " → evaluate_xai (BUS-BRA, methods=${METHODS})..."
    "${PYTHON_BIN}" evaluate_xai.py \
      --config  "${config_path}" \
      --checkpoint "${ckpt_path}" \
      --config_name "${cfg}" \
      --seed "${seed}" \
      --dataset busbra \
      --methods "${METHODS}" \
      --max_samples "${MAX_SAMPLES}" \
      --background_size "${BG_SIZE}" \
      --insdel_steps "${INSDEL_STEPS}" \
      ${SKIP_INSDEL} \
      --output_csv "${XAI_CSV}"

    # ── BUS-UCLM: XAI (eval_xai = 264 lesion ảnh) ────────────
    echo " → evaluate_xai (BUS-UCLM, eval_xai=264, methods=${METHODS})..."
    "${PYTHON_BIN}" evaluate_xai.py \
      --config  "${config_path}" \
      --checkpoint "${ckpt_path}" \
      --config_name "${cfg}" \
      --seed "${seed}" \
      --dataset busuclm \
      --busuclm_mode eval_xai \
      --methods "${METHODS}" \
      --max_samples "${MAX_SAMPLES}" \
      --background_size "${BG_SIZE}" \
      --insdel_steps "${INSDEL_STEPS}" \
      ${SKIP_INSDEL} \
      --output_csv "${XAI_CSV}"

  done
done

echo ""
echo "════════════════════════════════════════════════════════"
echo " DONE — Phase 5 Cross-dataset"
echo " CLS  → ${CLS_CSV}"
echo " XAI  → ${XAI_CSV}"
echo " mode=${MODE} | configs=${CONFIGS[*]} | seeds=${SEEDS[*]}"
echo "════════════════════════════════════════════════════════"
