"""Вывод фактических параметров среды PandaPickCube и PPO."""

from __future__ import annotations

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from mujoco_playground import registry
from mujoco_playground.config import manipulation_params

from config import ENV_NAME, reward_scales_dict
from device_utils import default_num_envs, default_torch_device
from experiments import DEFAULT_MAX_ITERS


def _pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def collect_default_parameters() -> dict:
    ppo = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()
    env_cfg = registry.get_default_config(ENV_NAME)
    return {
        "status": "collected",
        "environment": ENV_NAME,
        "algorithm": "PPO",
        "learning_rate": float(ppo["algorithm"]["learning_rate"]),
        "learning_rate_schedule": ppo["algorithm"].get("schedule"),
        "num_envs": default_num_envs(),
        "max_iters": DEFAULT_MAX_ITERS,
        "reward_scales": reward_scales_dict(env_cfg),
        "torch_device": default_torch_device(),
        "versions": {
            "playground": _pkg_version("playground"),
            "jax": _pkg_version("jax"),
            "mujoco": _pkg_version("mujoco"),
            "mujoco-mjx": _pkg_version("mujoco-mjx"),
            "rsl-rl-lib": _pkg_version("rsl-rl-lib"),
            "torch": _pkg_version("torch"),
        },
    }


def write_parameters_md(info: dict, path: Path) -> None:
    scales = info["reward_scales"]
    lines = [
        "# Исходные параметры обучения",
        "",
        "Значения сняты скриптом `show_params.py` из установленной версии библиотек.",
        "",
        "| Параметр | Файл / источник | Ключ конфигурации | Значение |",
        "|---|---|---|---|",
        f"| learning_rate | PPO config | algorithm.learning_rate | {info['learning_rate']} |",
        f"| learning_rate schedule | PPO config | algorithm.schedule | {info.get('learning_rate_schedule')} |",
        f"| num_envs | train.py / device_utils.py | --num_envs | {info['num_envs']} |",
        f"| max_iters | train.py | --max_iters | {info['max_iters']} |",
        f"| gripper_box | Environment config | reward_config.scales.gripper_box | {scales['gripper_box']} |",
        f"| box_target | Environment config | reward_config.scales.box_target | {scales['box_target']} |",
        f"| robot_target_qpos | Environment config | reward_config.scales.robot_target_qpos | {scales['robot_target_qpos']} |",
        f"| no_floor_collision | Environment config | reward_config.scales.no_floor_collision | {scales['no_floor_collision']} |",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    info = collect_default_parameters()
    results = Path("results")
    results.mkdir(exist_ok=True)
    json_path = results / "default_parameters.json"
    json_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    write_parameters_md(info, results / "parameters.md")

    scales = info["reward_scales"]
    print(f"Environment: {info['environment']}")
    print(f"Algorithm: {info['algorithm']}")
    print()
    print(f"Learning rate: {info['learning_rate']}")
    print(f"Number of environments: {info['num_envs']}")
    print(f"Max iterations: {info['max_iters']}")
    print()
    print("Reward scales:")
    print(f"    gripper_box: {scales['gripper_box']}")
    print(f"    box_target: {scales['box_target']}")
    print(f"    no_floor_collision: {scales['no_floor_collision']}")
    print(f"    robot_target_qpos: {scales['robot_target_qpos']}")
    print()
    print(f"Сохранено: {json_path}")


if __name__ == "__main__":
    main()
