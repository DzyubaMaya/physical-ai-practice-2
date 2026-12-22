"""Общий конфиг среды и RSL-RL для PandaPickCube.

Импортируется из train.py и inference.py — изменения здесь
автоматически применяются к обоим скриптам.
Архитектура Actor/Critic совпадает с Практикой №1.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Optional

ENV_NAME = "PandaPickCube"

# Гиперпараметры сети (совпадают с Практикой №1)
ACTOR_HIDDEN_DIMS = [512, 256, 128]
CRITIC_HIDDEN_DIMS = [512, 256, 128]
ACTIVATION = "elu"
INIT_NOISE_STD = 1.0

REWARD_KEYS = (
    "gripper_box",
    "box_target",
    "no_floor_collision",
    "robot_target_qpos",
)


def default_ppo_config() -> dict:
    """Возвращает конфигурацию PPO из MuJoCo Playground."""
    from mujoco_playground.config import manipulation_params

    return manipulation_params.rsl_rl_config(ENV_NAME).to_dict()


def default_learning_rate() -> float:
    cfg = default_ppo_config()
    return float(cfg["algorithm"]["learning_rate"])


def build_runner_cfg(obs_size, learning_rate: Optional[float] = None) -> dict:
    """Строит конфиг OnPolicyRunner для RSL-RL.

    Args:
        obs_size: raw_env.observation_size — int или dict (асимметричные obs).
        learning_rate: если задан, переопределяет algorithm.learning_rate.

    Returns:
        Словарь, готовый для передачи в OnPolicyRunner(..., train_cfg=...).
    """
    cfg = default_ppo_config()

    # Конвертируем старый формат playground (ключ «policy») в RSL-RL 3.x/5.x
    # (отдельные ключи «actor» и «critic» с полем class_name).
    print(f"{cfg=}")
    cfg.pop("policy", {})
    cfg["actor"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": ACTOR_HIDDEN_DIMS,
        "activation": ACTIVATION,
        "distribution_cfg": {
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": INIT_NOISE_STD,
        },
    }
    cfg["critic"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": CRITIC_HIDDEN_DIMS,
        "activation": ACTIVATION,
    }

    if learning_rate is not None:
        cfg.setdefault("algorithm", {})
        cfg["algorithm"]["learning_rate"] = float(learning_rate)

    if isinstance(obs_size, dict):
        cfg["obs_groups"] = {"actor": ["state"], "critic": ["privileged_state"]}
    else:
        cfg["obs_groups"] = {"actor": ["state"], "critic": ["state"]}
    print(f"{cfg=}")
    return cfg


def _unlock(env_cfg: Any):
    unlocked = getattr(env_cfg, "unlocked", None)
    if callable(unlocked):
        return unlocked()
    return nullcontext()


def apply_reward_overrides(env_cfg: Any, overrides: Optional[dict[str, Optional[float]]] = None) -> Any:
    """Переопределяет веса награды до registry.load(...)."""
    if not overrides:
        return env_cfg

    scales = env_cfg.reward_config.scales
    with _unlock(env_cfg):
        for key, value in overrides.items():
            if value is None:
                continue
            if key not in REWARD_KEYS:
                raise ValueError(f"Неизвестный вес награды: {key}")
            if isinstance(scales, dict):
                scales[key] = float(value)
            else:
                try:
                    scales[key] = float(value)
                except Exception:
                    setattr(scales, key, float(value))
    return env_cfg


def reward_scales_dict(env_cfg: Any) -> dict[str, float]:
    scales = env_cfg.reward_config.scales
    result = {}
    for key in REWARD_KEYS:
        if isinstance(scales, dict):
            result[key] = float(scales[key])
        else:
            result[key] = float(getattr(scales, key) if hasattr(scales, key) else scales[key])
    return result
