#!/usr/bin/env python3
"""Reset a LIBERO env and save a short random-action render video."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np


def frame_from_obs(obs: dict[str, Any], size: int) -> np.ndarray:
    from experiments.robot.libero.libero_utils import get_libero_image

    frame = get_libero_image(obs, resize_size=size)
    return np.asarray(frame, dtype=np.uint8)


def render_frame(env: Any, obs: dict[str, Any], size: int) -> np.ndarray:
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
    return frame_from_obs(obs, size)


def sample_action(env: Any, rng: np.random.Generator) -> np.ndarray:
    if hasattr(env, "action_space") and hasattr(env.action_space, "sample"):
        action = np.asarray(env.action_space.sample(), dtype=np.float32)
    else:
        action = rng.uniform(low=-0.05, high=0.05, size=(7,)).astype(np.float32)
        action[-1] = rng.choice([-1.0, 1.0])
    return action


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_suite_name", default=os.environ.get("LIBERO_TASK_SUITE", "libero_spatial"))
    parser.add_argument("--task_id", type=int, default=int(os.environ.get("LIBERO_TASK_ID", "0")))
    parser.add_argument("--episode_idx", type=int, default=int(os.environ.get("LIBERO_EPISODE_IDX", "0")))
    parser.add_argument("--max_steps", type=int, default=int(os.environ.get("LIBERO_MAX_STEPS", "80")))
    parser.add_argument("--env_img_res", type=int, default=int(os.environ.get("LIBERO_ENV_IMG_RES", "256")))
    parser.add_argument("--fps", type=int, default=int(os.environ.get("DEMO_FPS", "20")))
    parser.add_argument(
        "--output_path",
        default=os.path.join(os.environ.get("OUTPUT_DIR", "/workspace/outputs"), "libero_env_random.mp4"),
    )
    parser.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "7")))
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")

    from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
    from experiments.robot.robot_utils import set_seed_everywhere
    from libero.libero import benchmark

    set_seed_everywhere(args.seed)
    rng = np.random.default_rng(args.seed)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    task_suite = benchmark.get_benchmark_dict()[args.task_suite_name]()
    task = task_suite.get_task(args.task_id)
    initial_states = task_suite.get_task_init_states(args.task_id)
    init_state = initial_states[min(args.episode_idx, len(initial_states) - 1)]

    env, task_description = get_libero_env(task, "openvla", resolution=args.env_img_res)
    obs = env.reset()
    obs = env.set_init_state(init_state)

    frames: list[np.ndarray] = []
    for _ in range(10):
        obs, _, _, _ = env.step(get_libero_dummy_action("openvla"))
        frames.append(render_frame(env, obs, args.env_img_res))

    steps = 0
    success = False
    for steps in range(1, args.max_steps + 1):
        obs, _, done, _ = env.step(sample_action(env, rng))
        frames.append(render_frame(env, obs, args.env_img_res))
        if done:
            success = True
            break

    if hasattr(env, "close"):
        env.close()

    imageio.mimsave(output_path, frames, fps=args.fps)
    log = {
        "task_suite_name": args.task_suite_name,
        "task_id": args.task_id,
        "task_description": task_description,
        "success": bool(success),
        "steps": steps,
        "max_steps": args.max_steps,
        "output_path": str(output_path),
        "mode": "random_action_fallback",
    }
    log_path = output_path.with_suffix(".json")
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps(log, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
