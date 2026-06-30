# OpenVLA-OFT LIBERO Single-Rollout Demo

This repo is a minimal Docker build context for running one LIBERO rollout with an OpenVLA-OFT checkpoint and saving a video artifact.

The model checkpoint is not baked into the Docker image. It is downloaded at runtime by Hugging Face `from_pretrained` into `HF_HOME`, so image build/push stays small and the cache can be reused across runs.

The default checkpoint and task suite are:

- `OPENVLA_OFT_CKPT=moojink/openvla-7b-oft-finetuned-libero-spatial`
- `LIBERO_TASK_SUITE=libero_spatial`

You can switch to the other OpenVLA-OFT LIBERO checkpoints by changing both variables, for example:

- `moojink/openvla-7b-oft-finetuned-libero-object` with `LIBERO_TASK_SUITE=libero_object`
- `moojink/openvla-7b-oft-finetuned-libero-goal` with `LIBERO_TASK_SUITE=libero_goal`
- `moojink/openvla-7b-oft-finetuned-libero-10` with `LIBERO_TASK_SUITE=libero_10`

## Build and Push for MLXP

```bash
docker buildx build \
  --platform linux/amd64 \
  -t ksm83869203/openvla-oft-libero-demo:0.2 \
  --push .
```

Confirm the pushed image platform:

```bash
docker buildx imagetools inspect ksm83869203/openvla-oft-libero-demo:0.2
```

The output should include:

```text
Platform: linux/amd64
```

The Dockerfile uses the MLXP/Kubeflow Notebook-style base image:

```dockerfile
FROM mlx/notebook/kubeflow-jupyter-pytorch-cuda-full:2.7.0-pytorch2.3.0-cu124
```

It clones:

- `https://github.com/moojink/openvla-oft`
- `https://github.com/Lifelong-Robot-Learning/LIBERO`

It installs OpenVLA-OFT, LIBERO, LIBERO eval requirements, MuJoCo headless rendering packages, and the small demo video/logging dependencies. It keeps the base image's PyTorch/CUDA install and installs OpenVLA-OFT with `--no-deps` so `torch`, `torchvision`, and `torchaudio` are not reinstalled into the image.

It does not download `moojink/openvla-7b-oft-finetuned-libero-*` checkpoints during `docker build`.

The Dockerfile intentionally does not set a custom `CMD`; it inherits the Notebook base image startup behavior. Run the demo manually from the MLXP terminal after the Notebook is ready.

For a local Docker run, mount a host cache directory so the checkpoint is downloaded once and reused:

```bash
mkdir -p .cache/huggingface outputs
docker run --rm --gpus all \
  -e HF_TOKEN=<your-token> \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e MUJOCO_GL=egl \
  -e OPENVLA_OFT_CKPT=moojink/openvla-7b-oft-finetuned-libero-spatial \
  -e LIBERO_TASK_SUITE=libero_spatial \
  -e OUTPUT_DIR=/workspace/outputs \
  -v "$PWD/.cache/huggingface:/workspace/.cache/huggingface" \
  -v "$PWD/outputs:/workspace/outputs" \
  ksm83869203/openvla-oft-libero-demo:0.2 \
  bash scripts/run_libero_oft_demo.sh
```

## MLXP Notebook

Image:

```text
ksm83869203/openvla-oft-libero-demo:0.2
```

Environment Variables:

```text
HF_TOKEN=<your-token>
HF_HOME=/workspace/.cache/huggingface
MUJOCO_GL=egl
OPENVLA_OFT_CKPT=moojink/openvla-7b-oft-finetuned-libero-spatial
LIBERO_TASK_SUITE=libero_spatial
OUTPUT_DIR=/workspace/outputs
```

`HF_HOME` should point to a persistent MLXP workspace/cache path if available. Otherwise the checkpoint will be downloaded again when the runtime storage is recreated.

Run:

```bash
cd /workspace/openvla-oft
bash scripts/run_libero_oft_demo.sh
```

Expected output files:

- `/workspace/outputs/demo.mp4`
- `/workspace/outputs/demo.json`

The JSON log includes the selected task, success flag, step count, and samples from generated action chunks.

## Checks and Fallbacks

Check CUDA, Hugging Face auth, LIBERO import, and OpenVLA-OFT eval helper import:

```bash
python scripts/check_env.py
```

If full model loading is too heavy, first verify LIBERO reset/render and video saving without OpenVLA-OFT:

```bash
python scripts/check_libero_env.py \
  --task_suite_name libero_spatial \
  --output_path /workspace/outputs/libero_env_random.mp4
```

The main script runs this random-action fallback automatically after an OpenVLA-OFT failure unless `RUN_FALLBACK_ON_FAILURE=0`.

Full LIBERO demonstration datasets are not needed for a reset/render rollout. If you need them, set:

```bash
DOWNLOAD_LIBERO_DATASETS=1 bash scripts/run_libero_oft_demo.sh
```

## Useful Runtime Options

```bash
OPENVLA_OFT_CKPT=moojink/openvla-7b-oft-finetuned-libero-goal \
LIBERO_TASK_SUITE=libero_goal \
LIBERO_TASK_ID=0 \
LIBERO_EPISODE_IDX=0 \
LIBERO_MAX_STEPS=120 \
OUTPUT_DIR=/workspace/outputs \
bash scripts/run_libero_oft_demo.sh
```

Success criteria for the first pass:

- `torch.cuda.is_available() == True`
- checkpoint load/download succeeds
- LIBERO env reset succeeds
- a short rollout video is written
- `/workspace/outputs/demo.mp4` exists

## GitHub Clone Instead of Docker

If you push this repo to GitHub and clone it inside an external notebook, read [AGENTS.md](./AGENTS.md). It lists the gitignored files and directories that must be supplied at runtime, including `HF_TOKEN`, `HF_HOME`, upstream `openvla-oft/`, upstream `LIBERO/`, and `/workspace/outputs`. Use [.env.example](./.env.example) as the template for local runtime variables.
