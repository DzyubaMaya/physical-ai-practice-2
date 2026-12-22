"""TEST-04: независимость экспериментов — отличается один исследуемый параметр."""

from experiments import (
    EXPERIMENT_ORDER,
    EXPERIMENTS,
    assert_single_parameter_change,
    changed_keys,
    resolved_config,
    validate_all_experiments,
)


def test_five_experiments_are_defined():
    assert list(EXPERIMENTS) == list(EXPERIMENT_ORDER)
    assert set(EXPERIMENT_ORDER) == {
        "baseline",
        "max_iters_half",
        "box_target_strong",
        "qpos_strong",
        "learning_rate_low",
    }


def test_experiments_differ_by_one_parameter():
    """TEST-04."""
    validate_all_experiments()
    assert changed_keys("baseline") == []
    assert changed_keys("max_iters_half") == ["max_iters"]
    assert changed_keys("box_target_strong") == ["box_target"]
    assert changed_keys("qpos_strong") == ["robot_target_qpos"]
    assert changed_keys("learning_rate_low") == ["learning_rate"]
    for name in EXPERIMENT_ORDER:
        assert_single_parameter_change(name)


def test_modified_values():
    assert resolved_config("max_iters_half")["max_iters"] == 500
    assert resolved_config("box_target_strong")["box_target"] == 40.0
    assert resolved_config("qpos_strong")["robot_target_qpos"] == 30.0
    assert resolved_config("learning_rate_low")["learning_rate"] == 0.0003
    assert resolved_config("baseline")["box_target"] == 8.0
