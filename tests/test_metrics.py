"""TEST-06..TEST-10: Success Rate, порог 0.05 м, таблица и отклонения."""

from pathlib import Path

from metrics import (
    collect_experiment_row,
    delta,
    is_success,
    success_rate,
    write_experiments_csv,
    write_json,
)


def test_success_rate_fraction():
    """TEST-06: корректная доля успехов."""
    assert success_rate(0, 10) == 0.0
    assert success_rate(7, 10) == 70.0
    assert success_rate(10, 10) == 100.0


def test_success_threshold_is_strict():
    """TEST-07: успех только при расстоянии строго меньше 0.05 м."""
    assert is_success(0.049) is True
    assert is_success(0.05) is False
    assert is_success(0.051) is False


def test_metrics_table(tmp_path: Path):
    """TEST-08: таблица собирается из фактических файлов."""
    baseline_dir = tmp_path / "baseline"
    write_json(baseline_dir / "summary.json", {
        "mean_reward": 10.0,
        "training_time_sec": 12.5,
        "status": "completed",
        "parameter": "—",
    })
    write_json(baseline_dir / "inference_metrics.json", {
        "successful_episodes": 3,
        "episodes": 10,
        "mean_final_distance": 0.12,
    })
    row = collect_experiment_row("baseline", baseline_dir)
    assert row["mean_reward"] == 10.0
    assert row["successful_episodes"] == 3
    assert row["success_rate"] == 30.0
    csv_path = tmp_path / "experiments.csv"
    write_experiments_csv(csv_path, [row])
    text = csv_path.read_text(encoding="utf-8")
    assert "baseline" in text
    assert "30.0" in text


def test_deltas_against_baseline():
    """TEST-09: отклонения считаются относительно baseline."""
    assert delta(12.0, 10.0) == 2.0
    assert delta(20.0, 50.0) == -30.0
    assert delta(None, 10.0) is None


def test_missing_results_are_not_filled_with_fake_values(tmp_path: Path):
    """TEST-10: отсутствующие результаты не подменяются фиктивными числами."""
    empty_dir = tmp_path / "qpos_strong"
    empty_dir.mkdir()
    row = collect_experiment_row("qpos_strong", empty_dir)
    assert row["mean_reward"] is None
    assert row["success_rate"] is None
    assert row["training_time_sec"] is None
    assert row["successful_episodes"] is None
    assert row["status"] == "incomplete"
