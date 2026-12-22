"""Оценка обученной модели: 10 эпизодов, Success Rate, расстояние до цели.

Инференс выполняется в исходной среде, даже если обучение шло
с изменёнными весами награды.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import numpy as np
import torch
from mujoco_playground import registry

from config import ENV_NAME
from device_utils import apply_mjx_overrides_to_playground_cfg, default_torch_device
from inference import GRASP_Z_THRESHOLD, SUCCESS_THRESHOLD, build_runner, rollout_single_episode
from metrics import (
    EVAL_EPISODES,
    EVAL_SEED,
    find_latest_checkpoint,
    is_success,
    success_rate,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Оценка политики PandaPickCube")
    parser.add_argument("--experiment", type=str, default=None,
                        help="Имя эксперимента; чекпоинт ищется в logs/<experiment>/")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Путь к чекпоинту. Если не задан, берётся последний.")
    parser.add_argument("--episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--preview-episodes", type=int, default=2,
                        help="Сколько первых эпизодов записать в video.mp4")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Куда сохранить метрики и видео")
    return parser.parse_args()


def resolve_checkpoint(args: argparse.Namespace) -> Path:
    if args.checkpoint:
        return Path(args.checkpoint)
    if not args.experiment:
        raise SystemExit("Нужно указать --checkpoint или --experiment")
    latest = find_latest_checkpoint(Path("logs") / args.experiment)
    if latest is None:
        raise FileNotFoundError(f"Чекпоинт не найден в logs/{args.experiment}")
    return latest


def evaluate_checkpoint(
    checkpoint: Path,
    episodes: int,
    seed: int,
    device: str,
    preview_episodes: int,
    output_dir: Path,
) -> dict:
    torch.manual_seed(seed)
    runner = build_runner(str(checkpoint), device)
    policy = runner.get_inference_policy(device=device)

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    env = registry.load(ENV_NAME, config=env_cfg)
    is_dict_obs = isinstance(env.observation_size, dict)
    reset, step = jax.jit(env.reset), jax.jit(env.step)

    details = []
    video_frames = []
    video_error = None
    for ep in range(episodes):
        trajectory, reward, grasped, success, distance = rollout_single_episode(
            env, policy, jax.random.PRNGKey(seed + ep), env_cfg.episode_length,
            is_dict_obs, reset, step,
        )
        # Пересчитываем успех через общую функцию порога.
        success = is_success(distance, SUCCESS_THRESHOLD)
        q0 = np.asarray(trajectory[0].data.qpos)[:7]
        max_motion = max(
            float(np.linalg.norm(np.asarray(state.data.qpos)[:7] - q0))
            for state in trajectory
        )
        min_distance = min(
            float(np.linalg.norm(
                np.array(state.info["target_pos"]).flatten()
                - np.array([
                    float(state.data.qpos[..., 9]),
                    float(state.data.qpos[..., 10]),
                    float(state.data.qpos[..., 11]),
                ])
            ))
            for state in trajectory
        )
        details.append({
            "episode": ep + 1,
            "seed": seed + ep,
            "reward": float(reward),
            "grasped": bool(grasped),
            "success": bool(success),
            "final_distance_m": float(distance),
            "min_distance_m": float(min_distance),
            "max_joint_displacement_rad": float(max_motion),
        })
        print(
            f"{ep + 1}/{episodes}: reward={reward:.2f}; захват={grasped}; "
            f"успех={success}; расстояние={distance:.3f} м",
            flush=True,
        )
        if ep < preview_episodes and video_error is None:
            try:
                video_frames.extend(env.render(trajectory[::2], height=480, width=640))
            except Exception as exc:
                video_error = str(exc)
                video_frames.clear()

    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "video.mp4"
    if video_frames:
        try:
            import imageio.v3 as iio
            iio.imwrite(str(video_path), np.stack(video_frames), fps=1.0 / env.dt / 2)
        except Exception as exc:
            video_error = str(exc)

    successful = sum(1 for row in details if row["success"])
    payload = {
        "experiment": output_dir.name,
        "checkpoint": checkpoint.name,
        "episodes": len(details),
        "seed": seed,
        "successful_episodes": successful,
        "success_rate": success_rate(successful, len(details)),
        "grasps": sum(1 for row in details if row["grasped"]),
        "mean_final_distance": float(np.mean([row["final_distance_m"] for row in details])),
        "mean_min_distance": float(np.mean([row["min_distance_m"] for row in details])),
        "mean_inference_reward": float(np.mean([row["reward"] for row in details])),
        "mean_max_joint_displacement_rad": float(
            np.mean([row["max_joint_displacement_rad"] for row in details])
        ),
        "success_threshold_m": SUCCESS_THRESHOLD,
        "grasp_threshold_z_m": GRASP_Z_THRESHOLD,
        "video_error": video_error,
        "details": details,
    }
    write_json(output_dir / "inference_metrics.json", payload)
    print(
        f"Итого: захватов {payload['grasps']}/{episodes}, "
        f"success rate = {successful}/{episodes}"
    )
    if video_error:
        print("Видео не сохранено:", video_error)
    return payload


def main() -> None:
    args = parse_args()
    checkpoint = resolve_checkpoint(args)
    output_dir = Path(args.output_dir) if args.output_dir else checkpoint.parent
    device = default_torch_device(args.device)
    print(f"Чекпоинт: {checkpoint}")
    evaluate_checkpoint(
        checkpoint=checkpoint,
        episodes=args.episodes,
        seed=args.seed,
        device=device,
        preview_episodes=args.preview_episodes,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
