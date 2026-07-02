# OpenVLA-OFT + LIBERO MLXP Workspace

This repo tracks the upstream OpenVLA-OFT and LIBERO repositories as Git submodules so the same code can be moved into an MLXP notebook/runtime.

Tracked upstream repos:

- `openvla-oft/`: `https://github.com/moojink/openvla-oft.git`
- `LIBERO/`: `https://github.com/Lifelong-Robot-Learning/LIBERO.git`

Runtime artifacts are still intentionally untracked: Hugging Face caches, checkpoints, LIBERO datasets, logs, outputs, and generated videos.

## Clone

```bash
git clone --recurse-submodules <this-repo-url> openvla-oft-libero
cd openvla-oft-libero
```

If the repo was cloned without submodules:

```bash
git submodule update --init --recursive --depth 1
```

## MLXP Setup

Use Python 3.10 if possible. OpenVLA-OFT reports its LIBERO results with Python 3.10.14, PyTorch 2.2.0, and the custom OpenVLA-OFT transformers fork.

```bash
cd /workspace/openvla-oft-libero

python -m pip install --upgrade pip setuptools wheel
python -m pip install -e LIBERO

cd openvla-oft
python -m pip install -e .
python -m pip install -r experiments/robot/libero/libero_requirements.txt
```

Set runtime environment variables:

```bash
export HF_HOME=/workspace/.cache/huggingface
export MUJOCO_GL=egl
export HF_TOKEN=<your-huggingface-token>
```

If the selected Hugging Face checkpoint is private or gated, log in before running eval:

```bash
huggingface-cli login --token "$HF_TOKEN"
```

## Run LIBERO Eval

From the OpenVLA-OFT directory:

```bash
cd /workspace/openvla-oft-libero/openvla-oft

python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --num_trials_per_task 1 \
  --use_wandb False
```

Other official checkpoints:

```text
moojink/openvla-7b-oft-finetuned-libero-object   -> libero_object
moojink/openvla-7b-oft-finetuned-libero-goal     -> libero_goal
moojink/openvla-7b-oft-finetuned-libero-10       -> libero_10
```

## Video Output

The official OpenVLA-OFT eval script writes rollout videos under:

```text
openvla-oft/rollouts/<DATE>/*.mp4
```

It runs every task in the selected task suite. `--num_trials_per_task 1` reduces the episode count, but it still evaluates all tasks in that suite.

## Notes

The full LIBERO demonstration datasets are not required for pretrained checkpoint evaluation. They are only needed for training or dataset workflows. If rendering fails with EGL/OpenGL/MuJoCo errors, the MLXP image may need system packages such as `libegl1`, `libgl1`, `libglfw3`, `libglew-dev`, or `libosmesa6-dev`.
