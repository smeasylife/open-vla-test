# MLXP OpenVLA-OFT LIBERO Runbook

이 repo는 MLXP/Kubeflow/Jupyter 런타임에서 OpenVLA-OFT의 공식 LIBERO eval script를 그대로 실행하기 위한 작업공간이다.

중요한 원칙:

- 우리가 작성한 별도 rollout/demo script는 사용하지 않는다.
- `openvla-oft/experiments/robot/libero/run_libero_eval.py`를 실행한다.
- `openvla-oft/`와 `LIBERO/`는 Git submodule로 추적한다.
- Hugging Face token, checkpoint cache, LIBERO datasets, rollout videos, logs는 Git에 넣지 않는다.

## 1. Clone

MLXP terminal에서 이 repo를 submodule 포함으로 clone한다.

```bash
cd /workspace
git clone --recurse-submodules <this-repo-url> openvla-oft-libero
cd /workspace/openvla-oft-libero
```

이미 submodule 없이 clone했다면 다음을 실행한다.

```bash
git submodule update --init --recursive --depth 1
```

정상 상태 예시:

```bash
git submodule status
```

```text
<commit> LIBERO
<commit> openvla-oft
```

## 2. Runtime Variables

Hugging Face token은 MLXP environment variable이나 shell에서만 설정한다. `.env`는 커밋하지 않는다.

```bash
export HF_TOKEN=<your-huggingface-token>
export HF_HOME=/workspace/.cache/huggingface
export MUJOCO_GL=egl
```

checkpoint가 private/gated이면 로그인한다.

```bash
huggingface-cli login --token "$HF_TOKEN"
```

## 3. Install

가능하면 Python 3.10 환경에서 실행한다. OpenVLA-OFT 문서는 LIBERO 결과 기준 환경으로 Python 3.10.14, PyTorch 2.2.0, custom transformers fork를 언급한다.

이 repo root에서 LIBERO를 editable install 한다.

```bash
cd /workspace/openvla-oft-libero
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e LIBERO
```

OpenVLA-OFT 공식 의존성과 LIBERO eval 의존성을 설치한다.

```bash
cd /workspace/openvla-oft-libero/openvla-oft
python -m pip install -e .
python -m pip install -r experiments/robot/libero/libero_requirements.txt
```

## 4. Run Official Eval

LIBERO-Spatial checkpoint로 최소 trial을 실행한다.

```bash
cd /workspace/openvla-oft-libero/openvla-oft

python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --num_trials_per_task 1 \
  --use_wandb False
```

다른 official checkpoint를 쓸 때는 checkpoint와 task suite를 함께 맞춘다.

```text
moojink/openvla-7b-oft-finetuned-libero-spatial -> libero_spatial
moojink/openvla-7b-oft-finetuned-libero-object  -> libero_object
moojink/openvla-7b-oft-finetuned-libero-goal    -> libero_goal
moojink/openvla-7b-oft-finetuned-libero-10      -> libero_10
```

주의: `--num_trials_per_task 1`로 줄여도 선택한 task suite의 모든 task를 순회한다. 전체 실행 시간이 길 수 있다.

## 5. Check Outputs

공식 script는 rollout video를 다음 경로에 저장한다.

```text
/workspace/openvla-oft-libero/openvla-oft/rollouts/<DATE>/*.mp4
```

확인:

```bash
find /workspace/openvla-oft-libero/openvla-oft/rollouts -name '*.mp4' -maxdepth 3
```

## 6. If It Fails

`ModuleNotFoundError: libero`가 나오면 repo root에서 `python -m pip install -e LIBERO`를 다시 실행한다.

`ModuleNotFoundError`가 OpenVLA-OFT package에서 나오면 `openvla-oft/` 안에서 `python -m pip install -e .`를 다시 실행한다.

Hugging Face auth/download 오류가 나오면 `HF_TOKEN`, `HF_HOME`, `huggingface-cli login --token "$HF_TOKEN"` 상태를 확인한다.

EGL/OpenGL/MuJoCo/robosuite render 오류가 나오면 MLXP image에 headless rendering system package가 필요할 수 있다. 필요한 패키지 예시는 `libegl1`, `libgl1`, `libglfw3`, `libglew-dev`, `libosmesa6-dev`, `ffmpeg`이다.

GPU 메모리가 부족하면 더 작은 batch 옵션이 있는 문제가 아니라 7B checkpoint eval 자체가 무거운 것이다. OpenVLA-OFT README는 LIBERO sim benchmark inference에 약 16 GB VRAM을 요구한다고 적고 있다.

## 7. Do Not Commit

절대 커밋하지 않는다:

- `.env` 또는 `HF_TOKEN`
- `.cache/`, `huggingface/`, model checkpoint files
- `datasets/`, `data/`, LIBERO downloaded datasets
- `rollouts/`, `outputs/`, `logs/`, `wandb/`
- generated video files such as `*.mp4`, `*.gif`, `*.avi`, `*.mov`

submodule commit을 업데이트해야 할 때만 `openvla-oft/` 또는 `LIBERO/`의 gitlink 변경을 parent repo에 커밋한다.
