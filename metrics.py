"""Чистые функции метрик Практики №2.

Модуль не импортирует MuJoCo / JAX / PyTorch, чтобы тесты
можно было запускать без полного окружения обучения.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional

SUCCESS_THRESHOLD_M = 0.05
EVAL_EPISODES = 10
EVAL_SEED = 42
CHECKPOINT_RE = re.compile(r"^model_(\d+)\.pt$")


def is_success(distance_m: float, threshold_m: float = SUCCESS_THRESHOLD_M) -> bool:
    """Эпизод успешен, если расстояние строго меньше порога."""
    return float(distance_m) < float(threshold_m)


def success_rate(successful_episodes: int, total_episodes: int) -> float:
    """Success Rate в процентах."""
    if total_episodes <= 0:
        raise ValueError("total_episodes должен быть положительным")
    return 100.0 * float(successful_episodes) / float(total_episodes)


def checkpoint_iteration(path: str | Path) -> Optional[int]:
    match = CHECKPOINT_RE.match(Path(path).name)
    if match is None:
        return None
    return int(match.group(1))


def find_latest_checkpoint(directory: str | Path) -> Optional[Path]:
    """Возвращает чекпоинт с максимальным номером итерации."""
    directory = Path(directory)
    if not directory.is_dir():
        return None
    numbered: list[tuple[int, Path]] = []
    for path in directory.glob("model_*.pt"):
        iteration = checkpoint_iteration(path)
        if iteration is not None:
            numbered.append((iteration, path))
    if not numbered:
        return None
    numbered.sort(key=lambda item: item[0])
    return numbered[-1][1]


def load_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def delta(experiment_value: Optional[float], baseline_value: Optional[float]) -> Optional[float]:
    if experiment_value is None or baseline_value is None:
        return None
    return float(experiment_value) - float(baseline_value)


def collect_experiment_row(
    name: str,
    evidence_dir: str | Path,
    baseline_row: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Собирает строку сводной таблицы только из фактических файлов.

    Отсутствующие метрики остаются None и не заменяются нулями.
    """
    evidence_dir = Path(evidence_dir)
    summary = load_json(evidence_dir / "summary.json")
    inference = load_json(evidence_dir / "inference_metrics.json")
    config = load_json(evidence_dir / "config.json")
    command_path = evidence_dir / "command.txt"
    behavior_path = evidence_dir / "behavior.md"

    successful = inference.get("successful_episodes", summary.get("successful_episodes"))
    total = inference.get("episodes", summary.get("total_episodes"))
    sr = None
    if successful is not None and total:
        sr = success_rate(int(successful), int(total))

    mean_reward = summary.get("mean_reward")
    training_time = summary.get("training_time_sec")
    status = summary.get("status") or ("completed" if mean_reward is not None and sr is not None else "incomplete")

    row = {
        "experiment": name,
        "parameter": summary.get("parameter") or config.get("changed_parameter") or ("—" if name == "baseline" else None),
        "default_value": summary.get("default_value"),
        "experiment_value": summary.get("experiment_value"),
        "code_change": summary.get("code_change") or config.get("code_change"),
        "command": command_path.read_text(encoding="utf-8").strip() if command_path.is_file() else None,
        "mean_reward": mean_reward,
        "successful_episodes": successful,
        "total_episodes": total,
        "success_rate": sr,
        "training_time_sec": training_time,
        "mean_final_distance": inference.get("mean_final_distance", summary.get("mean_final_distance")),
        "delta_mean_reward": None,
        "delta_success_rate": None,
        "behavior": behavior_path.read_text(encoding="utf-8").strip() if behavior_path.is_file() else summary.get("behavior"),
        "status": status,
    }

    if name != "baseline" and baseline_row is not None:
        row["delta_mean_reward"] = delta(row["mean_reward"], baseline_row.get("mean_reward"))
        row["delta_success_rate"] = delta(row["success_rate"], baseline_row.get("success_rate"))
    return row


CSV_FIELDS = [
    "experiment",
    "parameter",
    "default_value",
    "experiment_value",
    "code_change",
    "command",
    "mean_reward",
    "successful_episodes",
    "total_episodes",
    "success_rate",
    "training_time_sec",
    "delta_mean_reward",
    "delta_success_rate",
    "behavior",
    "status",
]


def write_experiments_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in CSV_FIELDS})
