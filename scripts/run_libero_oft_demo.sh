#!/usr/bin/env bash
set -Eeuo pipefail

export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OPENVLA_OFT_CKPT="${OPENVLA_OFT_CKPT:-moojink/openvla-7b-oft-finetuned-libero-spatial}"
export LIBERO_TASK_SUITE="${LIBERO_TASK_SUITE:-libero_spatial}"
export OUTPUT_DIR="${OUTPUT_DIR:-/workspace/outputs}"
export LIBERO_MAX_STEPS="${LIBERO_MAX_STEPS:-120}"

mkdir -p "${HF_HOME}" "${OUTPUT_DIR}"

echo "OPENVLA_OFT_CKPT=${OPENVLA_OFT_CKPT}"
echo "LIBERO_TASK_SUITE=${LIBERO_TASK_SUITE}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "MUJOCO_GL=${MUJOCO_GL}"

python scripts/check_env.py

if [[ -n "${HF_TOKEN:-}" ]]; then
  python - <<'PY'
import os
from huggingface_hub import login

token = os.environ["HF_TOKEN"]
os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", token)
login(token=token, add_to_git_credential=False)
print("Hugging Face login: ok")
PY
else
  echo "HF_TOKEN is not set. Public checkpoints may work; gated/private checkpoints will fail."
fi

if [[ "${DOWNLOAD_LIBERO_DATASETS:-0}" == "1" ]]; then
  if [[ -f /workspace/LIBERO/benchmark_scripts/download_libero_datasets.py ]]; then
    python /workspace/LIBERO/benchmark_scripts/download_libero_datasets.py --datasets "${LIBERO_TASK_SUITE}"
  else
    echo "LIBERO dataset downloader was not found; continuing because reset/render assets are installed with LIBERO."
  fi
else
  echo "Skipping full LIBERO dataset download. Set DOWNLOAD_LIBERO_DATASETS=1 if demonstration datasets are needed."
fi

set +e
python scripts/run_single_libero_demo.py \
  --pretrained_checkpoint "${OPENVLA_OFT_CKPT}" \
  --task_suite_name "${LIBERO_TASK_SUITE}" \
  --output_path "${OUTPUT_DIR}/demo.mp4" \
  --max_steps "${LIBERO_MAX_STEPS}"
status=$?
set -e

if [[ "${status}" -eq 0 ]]; then
  echo "OpenVLA-OFT demo finished: ${OUTPUT_DIR}/demo.mp4"
  exit 0
fi

echo "OpenVLA-OFT demo failed with status ${status}."
if [[ "${RUN_FALLBACK_ON_FAILURE:-1}" == "1" ]]; then
  echo "Running LIBERO random-action render fallback: ${OUTPUT_DIR}/libero_env_random.mp4"
  python scripts/check_libero_env.py \
    --task_suite_name "${LIBERO_TASK_SUITE}" \
    --output_path "${OUTPUT_DIR}/libero_env_random.mp4" \
    --max_steps "${LIBERO_MAX_STEPS}" || true
fi

exit "${status}"
