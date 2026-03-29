#!/usr/bin/env bash
set -euo pipefail

MODE="dev"
if [[ "${1:-}" == "--mode" ]]; then
  MODE="${2:-dev}"
fi

if [[ "${MODE}" != "dev" && "${MODE}" != "full" ]]; then
  echo "Usage: bash scripts/run_all.sh --mode dev|full"
  exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
SAVE_ROOT="${SAVE_ROOT:-${PROJECT_ROOT}/checkpoints}"
RESULTS_DIR="${RESULTS_DIR:-${PROJECT_ROOT}/results}"
mkdir -p "${SAVE_ROOT}" "${RESULTS_DIR}"

CLS_CSV="${RESULTS_DIR}/classification_metrics.csv"
XAI_CSV="${RESULTS_DIR}/xai_metrics.csv"
rm -f "${CLS_CSV}" "${XAI_CSV}"

CONFIGS=(
  "config_a"
  "config_b"
  "config_c_0.3_0.3"
  "config_c_0.5_0.5"
  "config_c_0.7_0.3"
  "config_c_0.3_0.7"
)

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

for cfg in "${CONFIGS[@]}"; do
  config_path="configs/${cfg}.yaml"
  save_dir="${SAVE_ROOT}/${cfg}"
  mkdir -p "${save_dir}"

  for seed in "${SEEDS[@]}"; do
    echo "===================================================="
    echo "[RUN] config=${cfg} seed=${seed} mode=${MODE}"
    echo "===================================================="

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

    ckpt_path="${save_dir}/seed${seed}_last.pth"
    cm_png="${RESULTS_DIR}/confusion_matrix_${cfg}_seed${seed}.png"

    "${PYTHON_BIN}" evaluate_model.py \
      --config "${config_path}" \
      --checkpoint "${ckpt_path}" \
      --config_name "${cfg}" \
      --seed "${seed}" \
      --dataset busi \
      --split test \
      --output_csv "${CLS_CSV}" \
      --cm_png "${cm_png}"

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
  done
done

"${PYTHON_BIN}" ablation.py \
  --classification_csv "${CLS_CSV}" \
  --xai_csv "${XAI_CSV}" \
  --dataset busi \
  --split test \
  --xai_method ours \
  --output_table1 "${RESULTS_DIR}/ablation_table1_abc.csv" \
  --output_table2 "${RESULTS_DIR}/ablation_table2_lambda.csv"

echo "All done."
echo "Classification metrics: ${CLS_CSV}"
echo "XAI metrics: ${XAI_CSV}"
