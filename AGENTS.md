# External Notebook Setup Notes

This repo is meant to be safe to push to GitHub. It should contain only the demo scripts, Docker/build notes, and lightweight requirements. It should not contain Hugging Face tokens, model checkpoints, LIBERO datasets, generated videos, or cloned upstream repositories.

## What Is Intentionally Missing

The following paths are gitignored and must be created or downloaded in the target notebook/runtime:

- `.env`: optional local environment variable file copied from `.env.example`. Do not commit it.
- `.cache/huggingface/` or another `HF_HOME`: Hugging Face cache where OpenVLA-OFT checkpoints are downloaded at runtime.
- `outputs/`: generated videos and JSON logs, such as `demo.mp4` and `demo.json`.
- `openvla-oft/`: upstream `moojink/openvla-oft` clone if working from this repo as a standalone GitHub repo.
- `LIBERO/`: upstream `Lifelong-Robot-Learning/LIBERO` clone if working from this repo as a standalone GitHub repo.
- `datasets/` or `data/`: optional downloaded LIBERO datasets/assets if a workflow requires them.

## Required Secrets

Set the Hugging Face token in the notebook environment, not in a committed file:

```bash
export HF_TOKEN=<your-huggingface-token>
```

The token must have access to the selected checkpoint if the Hugging Face repo is private or gated.

You can also copy `.env.example` to `.env`, fill in `HF_TOKEN`, and export it in a shell:

```bash
set -a
source .env
set +a
```

## Required Runtime Environment Variables

Use these defaults for the first demo:

```bash
export HF_HOME=/workspace/.cache/huggingface
export MUJOCO_GL=egl
export OPENVLA_OFT_CKPT=moojink/openvla-7b-oft-finetuned-libero-spatial
export LIBERO_TASK_SUITE=libero_spatial
export OUTPUT_DIR=/workspace/outputs
```

Optional rollout controls:

```bash
export LIBERO_TASK_ID=0
export LIBERO_EPISODE_IDX=0
export LIBERO_MAX_STEPS=120
```

## External Notebook Clone Workflow

Use this when not using the Docker image and instead cloning this repo into an MLXP/Kubeflow/Jupyter notebook.

```bash
cd /workspace
git clone <this-repo-url> openvla-oft-libero-demo

git clone --depth=1 https://github.com/moojink/openvla-oft.git openvla-oft
git clone --depth=1 https://github.com/Lifelong-Robot-Learning/LIBERO.git LIBERO
```

Install dependencies from inside the upstream OpenVLA-OFT repo:

```bash
cd /workspace/openvla-oft
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r /workspace/openvla-oft-libero-demo/requirements-openvla-no-torch.txt
python -m pip install -e /workspace/LIBERO
python -m pip install -e . --no-deps
python -m pip install -r experiments/robot/libero/libero_requirements.txt
python -m pip install -r /workspace/openvla-oft-libero-demo/requirements-demo.txt
```

Copy or sync the demo scripts into the upstream OpenVLA-OFT repo because they import `experiments.robot.*` modules relative to that codebase:

```bash
cp -r /workspace/openvla-oft-libero-demo/scripts /workspace/openvla-oft/
chmod +x /workspace/openvla-oft/scripts/*.py /workspace/openvla-oft/scripts/run_libero_oft_demo.sh
```

Then run:

```bash
cd /workspace/openvla-oft
bash scripts/run_libero_oft_demo.sh
```

Expected outputs:

```text
/workspace/outputs/demo.mp4
/workspace/outputs/demo.json
```

If model loading fails, the script attempts the LIBERO-only fallback and may produce:

```text
/workspace/outputs/libero_env_random.mp4
/workspace/outputs/libero_env_random.json
```

If rendering fails with EGL, OpenGL, or MuJoCo library errors in a non-Docker notebook, the runtime may be missing system packages such as `libegl1`, `libgl1`, `libglfw3`, `libglew-dev`, or `libosmesa6-dev`. In that case, use the Docker image path or install the matching system packages if the notebook allows root package installation.

## Do Not Commit

Never commit:

- `HF_TOKEN` or any `.env` file with secrets.
- Hugging Face cache directories.
- Model checkpoint files.
- LIBERO downloaded datasets.
- Generated mp4/gif files.
- The cloned upstream `openvla-oft/` or `LIBERO/` folders.
