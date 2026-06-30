#!/usr/bin/env python3
"""Quick environment checks for the OpenVLA-OFT LIBERO demo container."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path


def print_kv(key: str, value: object) -> None:
    print(f"{key}: {value}")


def maybe_login_to_hf() -> None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        print("HF_TOKEN: not set")
        return

    os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", token)
    try:
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)
        print("HF_TOKEN: login ok")
    except Exception as exc:  # noqa: BLE001
        print(f"HF_TOKEN: login failed: {exc}")


def main() -> int:
    print_kv("python", sys.version.replace("\n", " "))
    print_kv("platform", platform.platform())
    print_kv("cwd", Path.cwd())
    for name in ("HF_HOME", "TRANSFORMERS_CACHE", "MUJOCO_GL", "OPENVLA_OFT_CKPT", "LIBERO_TASK_SUITE", "OUTPUT_DIR"):
        print_kv(name, os.environ.get(name))

    try:
        result = subprocess.run(["nvidia-smi"], check=False, text=True, capture_output=True)
        print("nvidia-smi:")
        print(result.stdout.strip() or result.stderr.strip())
    except FileNotFoundError:
        print("nvidia-smi: not found")

    import torch

    print_kv("torch", torch.__version__)
    print_kv("torch.cuda.is_available()", torch.cuda.is_available())
    print_kv("torch.cuda.device_count()", torch.cuda.device_count())
    if torch.cuda.is_available():
        print_kv("torch.cuda.get_device_name(0)", torch.cuda.get_device_name(0))

    maybe_login_to_hf()

    try:
        import libero  # noqa: F401

        print("import libero: ok")
    except Exception as exc:  # noqa: BLE001
        print(f"import libero: failed: {exc}")
        return 1

    try:
        from experiments.robot.libero.run_libero_eval import GenerateConfig  # noqa: F401

        print("import OpenVLA-OFT LIBERO eval helpers: ok")
    except Exception as exc:  # noqa: BLE001
        print(f"import OpenVLA-OFT LIBERO eval helpers: failed: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
