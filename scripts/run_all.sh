#!/usr/bin/env bash
set -euo pipefail

# ── Args ─────────────────────────────────────────────────────────
MODE="dev"
PHASE="all"   # all | train_eval | xai
EXP_NAME="${EXP_NAME:-}"

i=1
while [[ $i -le $# ]]; do
  case "${!i}" in
    --mode)   j=$((i+1)); MODE="${!j}";  i=$((i+2)) ;;
    --phase)  j=$((i+1)); PHASE="${!j}"; i=$((i+2)) ;;
    --exp)    j=$((i+1)); EXP_NAME="${!j}"; i=$((i+2)) ;;
    *)        i=$((i+1)) ;;
  esac
done

if [[ "${MODE}" != "dev" && "${MODE}" != "full" ]]; then
  echo "Usage: bash scripts/run_all.sh --mode dev|full [--phase all|train_eval|xai] [--exp EXP_NAME]"
  exit 1
fi
if [[ "${PHASE}" != "all" && "${PHASE}" != "train_eval" && "${PHASE}" != "xai" ]]; then
  echo "  --phase must be: all | train_eval | xai"
  exit 1
fi
if [[ -z "${EXP_NAME}" ]]; then
  EXP_NAME="${MODE}_$(date +%Y%m%d_%H%M%S)"
fi

# ── Paths ─────────────────────────────────────────────────────────
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export HF_HUB_ENABLE_HF_TRANSFER=0
PYTHON_BIN="${PYTHON_BIN:-/workspace/.venv/bin/python}"
SAVE_ROOT="${SAVE_ROOT:-${PROJECT_ROOT}/checkpoints}"
RESULTS_DIR="${PROJECT_ROOT}/results/${EXP_NAME}"
mkdir -p "${SAVE_ROOT}" "${RESULTS_DIR}"

CLS_CSV="${RESULTS_DIR}/classification_metrics.csv"
XAI_CSV="${RESULTS_DIR}/xai_metrics.csv"

CONFIGS=(
  "config_a"
  "config_b"
  "config_c_0.3_0.3"
  "config_c_0.5_0.5"
  "config_c_0.7_0.3"
  "config_c_0.3_0.7"
)
N_CONFIGS=${#CONFIGS[@]}

if [[ "${MODE}" == "dev" ]]; then
  SEEDS=(42)
  EPOCHS=2
  MAX_SAMPLES=32
  INSDEL_STEPS=20
  BG_SIZE=4
else
  SEEDS=(42 123 456)
  EPOCHS=""
  MAX_SAMPLES=0
  INSDEL_STEPS=50
  BG_SIZE=8
fi

echo "════════════════════════════════════════════════════════"
echo " MT-FaithXAI — run_all.sh"
echo " mode     : ${MODE}"
echo " phase    : ${PHASE}"
echo " exp_name : ${EXP_NAME}"
echo " seeds    : ${SEEDS[*]}"
echo " results  : ${RESULTS_DIR}"
echo "════════════════════════════════════════════════════════"

# ── Main loop ────────────────────────────────────────────────────
cfg_idx=0
for cfg in "${CONFIGS[@]}"; do
  cfg_idx=$((cfg_idx+1))
  config_path="configs/${cfg}.yaml"
  save_dir="${SAVE_ROOT}/${cfg}"
  mkdir -p "${save_dir}"

  for seed in "${SEEDS[@]}"; do
    echo ""
    echo "────────────────────────────────────────────────────────"
    echo " [${cfg_idx}/${N_CONFIGS}] config=${cfg}  seed=${seed}  mode=${MODE}"
    echo "────────────────────────────────────────────────────────"

    ckpt_path="${save_dir}/seed${seed}_last.pth"

    # ── Resume check: skip nếu đã train đủ epochs ──────────────
    should_train=true
    if [[ -f "${ckpt_path}" && -n "${EPOCHS}" ]]; then
      saved_epoch=$(
        "${PYTHON_BIN}" -c \
          "import torch; c=torch.load('${ckpt_path}',map_location='cpu'); print(c.get('epoch',0))" \
          2>/dev/null || echo 0
      )
      if [[ "${saved_epoch}" -ge "${EPOCHS}" ]]; then
        echo " → SKIP train: checkpoint exists (epoch ${saved_epoch}/${EPOCHS})"
        should_train=false
      else
        echo " → RESUME train from epoch ${saved_epoch}/${EPOCHS}"
      fi
    fi

    # ── Train ──────────────────────────────────────────────────
    if [[ "${PHASE}" != "xai" ]]; then
      if ${should_train}; then
        train_cmd=(
          "${PYTHON_BIN}" train.py
          --config "${config_path}"
          --seed "${seed}"
          --save_dir "${save_dir}"
        )
        if [[ -n "${EPOCHS}" ]]; then
          train_cmd+=(--epochs "${EPOCHS}")
        fi
        "${train_cmd[@]}"
      fi

      # ── evaluate_model ────────────────────────────────────────
      cm_png="${RESULTS_DIR}/confusion_matrix_${cfg}_seed${seed}.png"
      echo " → evaluate_model..."
      "${PYTHON_BIN}" evaluate_model.py \
        --config "${config_path}" \
        --checkpoint "${ckpt_path}" \
        --config_name "${cfg}" \
        --seed "${seed}" \
        --dataset busi \
        --split test \
        --output_csv "${CLS_CSV}" \
        --cm_png "${cm_png}"
    fi

    # ── evaluate_xai ─────────────────────────────────────────
    if [[ "${PHASE}" != "train_eval" ]]; then
      echo " → evaluate_xai (5 methods × ${MAX_SAMPLES:-all} samples)..."
      "${PYTHON_BIN}" evaluate_xai.py \
        --config "${config_path}" \
        --checkpoint "${ckpt_path}" \
        --config_name "${cfg}" \
        --seed "${seed}" \
        --dataset busi \
        --split test \
        --methods "ours,gradcam,gradcam++,shap,attn_rollout" \
        --max_samples "${MAX_SAMPLES}" \
        --insdel_steps "${INSDEL_STEPS}" \
        --background_size "${BG_SIZE}" \
        --output_csv "${XAI_CSV}"
    fi

  done
done

# ── Ablation (chỉ chạy khi có đủ cả 2 CSV) ───────────────────────
if [[ "${PHASE}" == "train_eval" ]]; then
  echo ""
  echo " → Skipping ablation (phase=train_eval: xai_metrics.csv not yet available)"
  echo " → Re-run with --phase xai or --phase all to generate ablation tables"
  echo "════════════════════════════════════════════════════════"
  echo " DONE — exp: ${EXP_NAME}"
  echo " Results: ${RESULTS_DIR}"
  echo "════════════════════════════════════════════════════════"
  exit 0
fi

echo ""
echo " → ablation..."
"${PYTHON_BIN}" ablation.py \
  --classification_csv "${CLS_CSV}" \
  --xai_csv "${XAI_CSV}" \
  --dataset busi \
  --split test \
  --xai_method ours \
  --output_table1 "${RESULTS_DIR}/ablation_table1_abc.csv" \
  --output_table2 "${RESULTS_DIR}/ablation_table2_lambda.csv"

echo ""
echo "════════════════════════════════════════════════════════"
echo " DONE — exp: ${EXP_NAME}"
echo " Results: ${RESULTS_DIR}"
echo "════════════════════════════════════════════════════════"
