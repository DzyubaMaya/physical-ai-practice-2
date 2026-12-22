"""Обучение Panda PickCube с RSL-RL (PPO).

Запуск:
    python3 train.py --exp_name baseline
    python3 train.py --exp_name max_iters_half --max_iters 500
    python3 train.py --exp_name box_target_strong --box_target 40.0
    python3 train.py --exp_name qpos_strong --robot_target_qpos 30.0
    python3 train.py --exp_name learning_rate_low --learning_rate 0.0003
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_num_envs,
    default_torch_device,
    rslrl_brax_wrapper_jax_device_rank,
)

import jax
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import (
    ENV_NAME,
    REWARD_KEYS,
    apply_reward_overrides,
    build_runner_cfg,
    reward_scales_dict,
)
from metrics import find_latest_checkpoint, write_json

jax.config.update("jax_default_matmul_precision", "highest")

DEFAULT_MAX_ITERS = 1001


class Tee:
    """Пишет поток одновременно в терминал и в файл журнала."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение PandaPickCube (RSL-RL PPO)")
    parser.add_argument("--exp_name", type=str, default=None,
                        help="Имя эксперимента (default: PandaPickCube_YYYYMMDD_HHMMSS)")
    parser.add_argument("--num_envs", type=int, default=None,
                        help="Число параллельных сред (по умолчанию: 4096 на CUDA, меньше на CPU/MPS)")
    parser.add_argument("--max_iters", type=int, default=DEFAULT_MAX_ITERS,
                        help="Количество итераций обучения (default: 1001)")
    parser.add_argument("--learning_rate", type=float, default=None,
                        help="Начальная скорость обучения PPO")
    parser.add_argument("--gripper_box", type=float, default=None,
                        help="Вес награды gripper_box")
    parser.add_argument("--box_target", type=float, default=None,
                        help="Вес награды box_target")
    parser.add_argument("--robot_target_qpos", type=float, default=None,
                        help="Вес награды robot_target_qpos")
    parser.add_argument("--no_floor_collision", type=float, default=None,
                        help="Вес награды no_floor_collision")
    parser.add_argument("--device", type=str, default=None,
                        help="Устройство PyTorch (по умолчанию: лучший доступный cuda/mps/cpu)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Путь к чекпоинту для продолжения обучения")
    parser.add_argument("--save_interval", type=int, default=50,
                        help="Интервал сохранения чекпоинтов (default: 50)")
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed (default: 1)")
    parser.add_argument("--force", action="store_true",
                        help="Разрешить повторный запуск в той же папке")
    return parser.parse_args()


def resolve_log_dir(args) -> str:
    """Возвращает директорию лога и создаёт её."""
    if args.exp_name:
        exp_name = args.exp_name
    elif args.resume:
        exp_name = os.path.basename(os.path.dirname(os.path.abspath(args.resume)))
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"{ENV_NAME}_{timestamp}"

    log_dir = os.path.join("logs", exp_name)
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


def reward_overrides_from_args(args: argparse.Namespace) -> dict[str, float]:
    overrides = {}
    for key in REWARD_KEYS:
        value = getattr(args, key)
        if value is not None:
            overrides[key] = float(value)
    return overrides


def command_from_args(args: argparse.Namespace) -> str:
    parts = ["python3", "train.py"]
    mapping = {
        "--exp_name": args.exp_name,
        "--num_envs": args.num_envs,
        "--max_iters": args.max_iters,
        "--learning_rate": args.learning_rate,
        "--gripper_box": args.gripper_box,
        "--box_target": args.box_target,
        "--robot_target_qpos": args.robot_target_qpos,
        "--no_floor_collision": args.no_floor_collision,
        "--seed": args.seed,
        "--device": args.device,
        "--resume": args.resume,
        "--save_interval": args.save_interval,
    }
    for flag, value in mapping.items():
        if value is not None:
            parts.extend([flag, str(value)])
    return " ".join(parts)


def read_final_mean_reward(log_dir: str) -> float | None:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return None

    event_files = list(Path(log_dir).glob("events.out.tfevents.*"))
    if not event_files:
        return None
    accumulator = EventAccumulator(log_dir, size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = accumulator.Tags().get("scalars", [])
    tag = "Train/mean_reward" if "Train/mean_reward" in tags else None
    if tag is None:
        for candidate in tags:
            if "mean_reward" in candidate.lower():
                tag = candidate
                break
    if tag is None:
        return None
    values = accumulator.Scalars(tag)
    if not values:
        return None
    return float(values[-1].value)


def write_training_metrics_csv(log_dir: str) -> None:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return

    event_files = list(Path(log_dir).glob("events.out.tfevents.*"))
    if not event_files:
        return
    accumulator = EventAccumulator(log_dir, size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = accumulator.Tags().get("scalars", [])
    tag = "Train/mean_reward" if "Train/mean_reward" in tags else None
    if tag is None:
        return
    rows = accumulator.Scalars(tag)
    csv_path = Path(log_dir) / "training_metrics.csv"
    with csv_path.open("w", encoding="utf-8") as handle:
        handle.write("iteration,mean_reward\n")
        for point in rows:
            handle.write(f"{point.step},{point.value}\n")


def main():
    args = parse_args()

    device = default_torch_device(args.device)
    num_envs = default_num_envs(args.num_envs)
    device_rank = rslrl_brax_wrapper_jax_device_rank(device)

    if "cuda" in device and jax.default_backend() != "gpu":
        raise SystemExit(
            "JAX не видит GPU (backend: "
            f"{jax.default_backend()}). Переустановите JAX ячейкой «Установка зависимостей», "
            "сделайте Runtime → Restart runtime и запустите обучение снова."
        )

    log_dir = resolve_log_dir(args)
    summary_path = Path(log_dir) / "training_summary.json"
    previous = {}
    if summary_path.is_file():
        try:
            previous = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = {}
    if previous.get("status") == "completed" and not args.resume and not args.force:
        raise RuntimeError(
            f"Запуск {log_dir} уже завершён. Сохраните прежние результаты "
            "или передайте --resume / --force."
        )

    log_file = open(Path(log_dir) / "train.log", "a", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    try:
        _run_training(args, device, num_envs, device_rank, log_dir, summary_path)
    finally:
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        log_file.close()


def _run_training(args, device, num_envs, device_rank, log_dir, summary_path):
    torch.manual_seed(args.seed)

    print(f"Среда:            {ENV_NAME}")
    print(f"Устройство:       {device}")
    print(f"Параллельных сред: {num_envs}")
    print(f"Итерации:         {args.max_iters}")
    print(f"Лог/чекпоинты:    {log_dir}")
    print()

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    apply_reward_overrides(env_cfg, reward_overrides_from_args(args))
    raw_env = registry.load(ENV_NAME, config=env_cfg)

    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=num_envs,
        seed=args.seed,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=device_rank,
    )
    brax_env.device = torch.device(device)
    # RSL-RL 3.x Logger обращается к env.cfg, которого нет в RSLRLBraxWrapper
    brax_env.cfg = {}

    cfg_dict = build_runner_cfg(raw_env.observation_size, learning_rate=args.learning_rate)
    cfg_dict["seed"] = args.seed
    cfg_dict["max_iterations"] = args.max_iters
    cfg_dict["save_interval"] = args.save_interval
    cfg_dict["logger"] = "tensorboard"

    command = command_from_args(args)
    Path(log_dir, "command.txt").write_text(command + "\n", encoding="utf-8")

    metadata = {
        "experiment": args.exp_name,
        "num_envs": num_envs,
        "max_iters": args.max_iters,
        "seed": args.seed,
        "device": device,
        "learning_rate": float(cfg_dict["algorithm"]["learning_rate"]),
        "learning_rate_schedule": cfg_dict["algorithm"].get("schedule"),
        "reward_scales": reward_scales_dict(env_cfg),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "command": command,
    }
    write_json(Path(log_dir) / "run_settings.json", metadata)

    config_path = os.path.join(log_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(cfg_dict, f, indent=2, default=str)
    print(f"Конфиг сохранён: {config_path}")
    print("learning_rate:", cfg_dict["algorithm"]["learning_rate"])
    print("reward_scales:", metadata["reward_scales"])

    runner = OnPolicyRunner(brax_env, cfg_dict, log_dir, device=device)

    previous_seconds = 0.0
    resume_count = 0
    start_iter = 0
    if args.resume:
        print(f"Загрузка чекпоинта: {args.resume}")
        infos = runner.load(args.resume, map_location=device) or {}
        previous_seconds = float(infos.get("training_seconds", 0.0))
        resume_count = int(infos.get("resume_count", 0)) + 1
        start_iter = int(getattr(runner, "current_learning_iteration", 0))
        latest = find_latest_checkpoint(log_dir)
        if latest is not None:
            ckpt_iter = int(latest.stem.split("_")[-1])
            # В RSL-RL 5.x checkpoint хранит индекс уже выполненной итерации.
            if start_iter == ckpt_iter:
                start_iter += 1
                runner.current_learning_iteration = start_iter

    remaining = args.max_iters - start_iter
    if remaining < 0:
        raise RuntimeError("Чекпоинт выходит за пределы плана эксперимента")

    print("=" * 60)
    print("  Начинаю обучение...")
    print("=" * 60)
    print()

    t_start = time.time()
    original_save = runner.save

    def save_safely(path, infos=None):
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        writer = getattr(getattr(runner, "logger", None), "writer", None)
        if writer is not None and hasattr(writer, "flush"):
            writer.flush()
        details = dict(infos or {})
        details.update(
            training_seconds=previous_seconds + time.time() - t_start,
            resume_count=resume_count,
        )
        original_save(str(tmp), infos=details)
        os.replace(tmp, path)
        print(f"Сохранён чекпоинт: {path.name}", flush=True)

    runner.save = save_safely

    status = "completed"
    try:
        if remaining:
            print(f"Итераций осталось: {remaining} из {args.max_iters}", flush=True)
            runner.learn(
                num_learning_iterations=remaining,
                init_at_random_ep_len=False,
            )
        elapsed = previous_seconds + (time.time() - t_start if remaining else 0.0)
    except Exception:
        status = "failed"
        elapsed = previous_seconds + (time.time() - t_start)
        metadata.update(
            finished_at=datetime.now().isoformat(timespec="seconds"),
            training_seconds=elapsed,
            resume_count=resume_count,
            status=status,
        )
        write_json(summary_path, metadata)
        raise

    mean_reward = read_final_mean_reward(log_dir)
    write_training_metrics_csv(log_dir)
    metadata.update(
        finished_at=datetime.now().isoformat(timespec="seconds"),
        training_seconds=elapsed,
        training_time_sec=elapsed,
        mean_reward=mean_reward,
        resume_count=resume_count,
        status=status,
    )
    write_json(summary_path, metadata)
    write_json(Path(log_dir) / "summary.json", metadata)

    print()
    print("=" * 60)
    print(f"  Обучение завершено за {elapsed:.0f} с ({elapsed / 60:.1f} мин)")
    print(f"  mean_reward: {mean_reward}")
    print(f"  Логи и чекпоинты: {log_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
