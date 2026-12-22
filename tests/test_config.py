"""TEST-01, TEST-02, TEST-03: базовая конфигурация и переопределения."""

from types import SimpleNamespace

import pytest

from config import (
    ACTOR_HIDDEN_DIMS,
    CRITIC_HIDDEN_DIMS,
    apply_reward_overrides,
    build_runner_cfg,
    default_learning_rate,
)


def _dummy_env_cfg():
    scales = SimpleNamespace(
        gripper_box=4.0,
        box_target=8.0,
        no_floor_collision=0.25,
        robot_target_qpos=0.3,
    )
    return SimpleNamespace(reward_config=SimpleNamespace(scales=scales))


def test_baseline_network_architecture():
    """TEST-01: архитектура Actor/Critic совпадает с Практикой №1."""
    assert ACTOR_HIDDEN_DIMS == [512, 256, 128]
    assert CRITIC_HIDDEN_DIMS == [512, 256, 128]


def test_baseline_ppo_config():
    """TEST-01: базовая конфигурация PPO содержит learning_rate."""
    pytest.importorskip("mujoco_playground")
    cfg = build_runner_cfg(obs_size=16)
    assert cfg["algorithm"]["class_name"] == "PPO"
    assert "learning_rate" in cfg["algorithm"]
    assert cfg["actor"]["hidden_dims"] == ACTOR_HIDDEN_DIMS
    assert cfg["critic"]["hidden_dims"] == CRITIC_HIDDEN_DIMS


def test_learning_rate_override():
    """TEST-02: learning_rate переопределяется и остальные ключи сохраняются."""
    pytest.importorskip("mujoco_playground")
    default_lr = default_learning_rate()
    cfg = build_runner_cfg(obs_size=16, learning_rate=0.0003)
    assert cfg["algorithm"]["learning_rate"] == 0.0003
    assert isinstance(default_lr, float)
    assert cfg["algorithm"]["class_name"] == "PPO"


def test_reward_override_before_env_creation():
    """TEST-03: вес награды меняется в конфиге до создания среды."""
    env_cfg = _dummy_env_cfg()
    apply_reward_overrides(env_cfg, {"box_target": 40.0})
    assert env_cfg.reward_config.scales.box_target == 40.0
    assert env_cfg.reward_config.scales.gripper_box == 4.0
    assert env_cfg.reward_config.scales.robot_target_qpos == 0.3
