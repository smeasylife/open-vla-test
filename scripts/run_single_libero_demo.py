#!/usr/bin/env python3
"""Run one OpenVLA-OFT LIBERO rollout and save an mp4 plus a compact JSON log."""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np


def maybe_login_to_hf() -> None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        return
    os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", token)
    from huggingface_hub import login

    login(token=token, add_to_git_credential=False)


def render_frame(env: Any, obs: dict[str, Any], size: int) -> np.ndarray:
    from experiments.robot.libero.libero_utils import get_libero_image

    for call in (
        lambda: env.render(mode="rgb_array"),
        lambda: env.render(),
    ):
        try:
            frame = call()
        except TypeError:
            continue
        except Exception:
            continue
        if frame is None:
            continue
        if isinstance(frame, tuple):
            frame = frame[0]
        frame = np.asarray(frame)
        if frame.ndim == 3:
            return frame.astype(np.uint8)

    return np.asarray(get_libero_image(obs, resize_size=size), dtype=np.uint8)


def to_serializable_actions(actions: np.ndarray, max_rows: int = 3) -> list[list[float]]:
    flat = np.asarray(actions, dtype=np.float32)
    if flat.ndim == 1:
        flat = flat[None, :]
    return [[round(float(x), 5) for x in row] for row in flat[:max_rows]]


def build_generate_config(args: argparse.Namespace) -> Any:
    from experiments.robot.libero.run_libero_eval import GenerateConfig

    return GenerateConfig(
        pretrained_checkpoint=args.pretrained_checkpoint,
        task_suite_name=args.task_suite_name,
        num_trials_per_task=args.num_trials_per_task,
        use_wandb=False,
        local_log_dir=str(Path(args.output_path).parent / "logs"),
        seed=args.seed,
        env_img_res=args.env_img_res,
        center_crop=True,
        use_l1_regression=True,
        use_diffusion=False,
        use_film=False,
        use_proprio=True,
        num_images_in_input=2,
        num_open_loop_steps=args.num_open_loop_steps,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pretrained_checkpoint",
        default=os.environ.get("OPENVLA_OFT_CKPT", "moojink/openvla-7b-oft-finetuned-libero-spatial"),
    )
    parser.add_argument("--task_suite_name", default=os.environ.get("LIBERO_TASK_SUITE", "libero_spatial"))
    parser.add_argument("--task_id", type=int, default=int(os.environ.get("LIBERO_TASK_ID", "0")))
    parser.add_argument("--episode_idx", type=int, default=int(os.environ.get("LIBERO_EPISODE_IDX", "0")))
    parser.add_argument("--num_trials_per_task", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=int(os.environ.get("LIBERO_MAX_STEPS", "120")))
    parser.add_argument("--env_img_res", type=int, default=int(os.environ.get("LIBERO_ENV_IMG_RES", "256")))
    parser.add_argument("--fps", type=int, default=int(os.environ.get("DEMO_FPS", "20")))
    parser.add_argument("--num_open_loop_steps", type=int, default=int(os.environ.get("NUM_OPEN_LOOP_STEPS", "8")))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "7")))
    parser.add_argument(
        "--output_path",
        default=os.path.join(os.environ.get("OUTPUT_DIR", "/workspace/outputs"), "demo.mp4"),
    )
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    maybe_login_to_hf()

    from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
    from experiments.robot.libero.run_libero_eval import (
        get_action,
        initialize_model,
        prepare_observation,
        process_action,
    )
    from experiments.robot.robot_utils import get_image_resize_size, set_seed_everywhere
    from libero.libero import benchmark

    cfg = build_generate_config(args)
    set_seed_everywhere(cfg.seed)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoint: {cfg.pretrained_checkpoint}")
    model, action_head, proprio_projector, noisy_action_projector, processor = initialize_model(cfg)
    resize_size = get_image_resize_size(cfg)

    task_suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    task = task_suite.get_task(args.task_id)
    initial_states = task_suite.get_task_init_states(args.task_id)
    init_state = initial_states[min(args.episode_idx, len(initial_states) - 1)]

    env, task_description = get_libero_env(task, cfg.model_family, resolution=cfg.env_img_res)
    obs = env.reset()
    obs = env.set_init_state(init_state)

    frames: list[np.ndarray] = []
    for _ in range(10):
        obs, _, _, _ = env.step(get_libero_dummy_action("openvla"))
        frames.append(render_frame(env, obs, cfg.env_img_res))

    replay_images: list[np.ndarray] = []
    action_queue: deque[np.ndarray] = deque()
    action_chunk_samples: list[list[list[float]]] = []
    steps = 0
    success = False

    for steps in range(1, args.max_steps + 1):
        observation, img = prepare_observation(obs, resize_size)
        replay_images.append(img)

        if not action_queue:
            actions = np.asarray(
                get_action(
                    cfg,
                    model,
                    observation,
                    task_description,
                    processor=processor,
                    action_head=action_head,
                    proprio_projector=proprio_projector,
                    noisy_action_projector=noisy_action_projector,
                    use_film=cfg.use_film,
                )
            )
            action_chunk_samples.append(to_serializable_actions(actions))
            if actions.ndim == 1:
                action_queue.append(actions)
            else:
                for row in actions:
                    action_queue.append(row)

        action = process_action(np.asarray(action_queue.popleft()), model_family="openvla")
        obs, _, done, _ = env.step(action.tolist())
        frames.append(render_frame(env, obs, cfg.env_img_res))

        if done:
            success = True
            break

    if hasattr(env, "close"):
        env.close()

    if not frames and replay_images:
        frames = [np.asarray(frame, dtype=np.uint8) for frame in replay_images]
    imageio.mimsave(output_path, frames, fps=args.fps)

    log = {
        "pretrained_checkpoint": cfg.pretrained_checkpoint,
        "task_suite_name": cfg.task_suite_name,
        "task_id": args.task_id,
        "episode_idx": args.episode_idx,
        "task_description": task_description,
        "success": bool(success),
        "steps": steps,
        "max_steps": args.max_steps,
        "num_action_chunks": len(action_chunk_samples),
        "action_chunk_samples": action_chunk_samples[:5],
        "output_path": str(output_path),
    }
    log_path = output_path.with_suffix(".json")
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps(log, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
