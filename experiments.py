"""Конфигурации пяти независимых экспериментов Практики №2.

Каждый модифицированный запуск отличается от baseline ровно одним
исследуемым параметром.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

DEFAULT_MAX_ITERS = 1001
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_NUM_ENVS_CUDA = 4096
HALF_MAX_ITERS = DEFAULT_MAX_ITERS // 2  # 500
LOW_LEARNING_RATE = 0.0003

RESEARCH_KEYS = (
    "num_envs",
    "max_iters",
    "learning_rate",
    "gripper_box",
    "box_target",
    "robot_target_qpos",
    "no_floor_collision",
)

BASELINE_DEFAULTS: dict[str, Any] = {
    "num_envs": None,  # фактическое число задаётся при запуске
    "max_iters": DEFAULT_MAX_ITERS,
    "learning_rate": DEFAULT_LEARNING_RATE,
    "gripper_box": 4.0,
    "box_target": 8.0,
    "robot_target_qpos": 0.3,
    "no_floor_collision": 0.25,
    "seed": 1,
}

EXPERIMENT_ORDER = (
    "baseline",
    "max_iters_half",
    "box_target_strong",
    "qpos_strong",
    "learning_rate_low",
)

# Пустой словарь = baseline без изменений.
EXPERIMENTS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "max_iters_half": {"max_iters": HALF_MAX_ITERS},
    "box_target_strong": {"box_target": 40.0},
    "qpos_strong": {"robot_target_qpos": 30.0},
    "learning_rate_low": {"learning_rate": LOW_LEARNING_RATE},
}

PARAMETER_LABELS = {
    "baseline": "—",
    "max_iters_half": "max_iters",
    "box_target_strong": "box_target",
    "qpos_strong": "robot_target_qpos",
    "learning_rate_low": "learning_rate",
}


def resolved_config(name: str, num_envs: int | None = None) -> dict[str, Any]:
    if name not in EXPERIMENTS:
        raise KeyError(f"Неизвестный эксперимент: {name}")
    cfg = deepcopy(BASELINE_DEFAULTS)
    if num_envs is not None:
        cfg["num_envs"] = num_envs
    cfg.update(EXPERIMENTS[name])
    cfg["experiment"] = name
    return cfg


def changed_keys(name: str) -> list[str]:
    baseline = resolved_config("baseline")
    current = resolved_config(name)
    keys = []
    for key in RESEARCH_KEYS:
        if baseline.get(key) != current.get(key):
            keys.append(key)
    return keys


def assert_single_parameter_change(name: str) -> None:
    if name == "baseline":
        if EXPERIMENTS[name]:
            raise AssertionError("baseline не должен содержать переопределений")
        return
    changed = changed_keys(name)
    if len(changed) != 1:
        raise AssertionError(
            f"{name} должен отличаться от baseline ровно одним параметром, сейчас: {changed}"
        )


def train_cli_args(name: str, num_envs: int | None = None, seed: int = 1) -> list[str]:
    cfg = resolved_config(name, num_envs=num_envs)
    args = ["--exp_name", name, "--max_iters", str(cfg["max_iters"]), "--seed", str(seed)]
    if cfg["num_envs"] is not None:
        args.extend(["--num_envs", str(cfg["num_envs"])])
    if name != "baseline":
        changed = changed_keys(name)[0]
        if changed in {"learning_rate", "gripper_box", "box_target", "robot_target_qpos", "no_floor_collision"}:
            args.extend([f"--{changed}", str(cfg[changed])])
    return args


def code_change_text(name: str) -> str:
    if name == "baseline":
        return "без изменений относительно исходной конфигурации"
    cfg = resolved_config(name)
    key = changed_keys(name)[0]
    return f"{key}: {BASELINE_DEFAULTS[key]} → {cfg[key]}"


def validate_all_experiments() -> None:
    for name in EXPERIMENT_ORDER:
        assert_single_parameter_change(name)
