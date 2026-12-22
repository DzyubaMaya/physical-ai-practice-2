"""Сбор результатов экспериментов, сводный CSV и сравнительные графики.

Графики строятся только по фактическим данным запусков.
Отсутствующие результаты не заменяются фиктивными значениями.
"""

from __future__ import annotations

import csv
from pathlib import Path

from experiments import EXPERIMENT_ORDER
from metrics import collect_experiment_row, load_json, write_experiments_csv

RESULTS = Path("results")
PLOTS = RESULTS / "plots"
EVIDENCE = RESULTS / "evidence"


def _read_curve(experiment: str) -> list[tuple[int, float]]:
    candidates = [
        EVIDENCE / experiment / "training_metrics.csv",
        Path("logs") / experiment / "training_metrics.csv",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        points = []
        with path.open(encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                points.append((int(float(row["iteration"])), float(row["mean_reward"])))
        if points:
            return points
    return []


def collect_rows() -> list[dict]:
    rows = []
    baseline_row = None
    for name in EXPERIMENT_ORDER:
        evidence_dir = EVIDENCE / name
        log_dir = Path("logs") / name
        source = evidence_dir if (evidence_dir / "summary.json").is_file() else log_dir
        row = collect_experiment_row(name, source, baseline_row=baseline_row)
        if name == "baseline":
            baseline_row = row
        rows.append(row)
    return rows


def _fmt(value, digits=2):
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown_table(rows: list[dict], path: Path) -> None:
    lines = [
        "| Эксперимент | Mean Reward | SR (k/10) | Время, с | ΔReward | ΔSR, п.п. | Поведение |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        sr = "—"
        if row.get("successful_episodes") is not None and row.get("total_episodes"):
            sr = f"{int(row['successful_episodes'])}/{int(row['total_episodes'])}"
        delta_r = "—" if row["experiment"] == "baseline" else _fmt(row.get("delta_mean_reward"))
        delta_sr = "—" if row["experiment"] == "baseline" else _fmt(row.get("delta_success_rate"))
        lines.append(
            f"| {row['experiment']} | {_fmt(row.get('mean_reward'))} | {sr} | "
            f"{_fmt(row.get('training_time_sec'), 1)} | {delta_r} | {delta_sr} | "
            f"{(row.get('behavior') or row.get('status') or '—')} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_results(rows: list[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен, графики пропущены")
        return

    PLOTS.mkdir(parents=True, exist_ok=True)

    curves = {name: _read_curve(name) for name in EXPERIMENT_ORDER}
    available_curves = {name: pts for name, pts in curves.items() if pts}
    if available_curves:
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, points in available_curves.items():
            xs, ys = zip(*points)
            ax.plot(xs, ys, label=name, linewidth=1.2)
        ax.set_xlabel("Итерация")
        ax.set_ylabel("Средняя награда обучения")
        ax.set_title("Кривые обучения пяти экспериментов")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOTS / "learning_curves.png", dpi=150)
        plt.close(fig)

    sr_rows = [row for row in rows if row.get("success_rate") is not None]
    if sr_rows:
        fig, ax = plt.subplots(figsize=(9, 4))
        labels = [row["experiment"] for row in sr_rows]
        values = [row["success_rate"] for row in sr_rows]
        bars = ax.bar(labels, values)
        annotations = [
            f"{int(row['successful_episodes'])}/{int(row['total_episodes'])}"
            for row in sr_rows
        ]
        ax.bar_label(bars, labels=annotations)
        ax.set_ylabel("Success Rate, %")
        ax.set_ylim(0, 110)
        ax.set_title("Успешность доставки кубика")
        ax.tick_params(axis="x", labelrotation=15)
        fig.tight_layout()
        fig.savefig(PLOTS / "success_rate.png", dpi=150)
        plt.close(fig)

    time_rows = [row for row in rows if row.get("training_time_sec") is not None]
    if time_rows:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar([row["experiment"] for row in time_rows],
               [row["training_time_sec"] for row in time_rows])
        ax.set_ylabel("Время обучения, с")
        ax.set_title("Длительность обучения без инференса")
        ax.tick_params(axis="x", labelrotation=15)
        fig.tight_layout()
        fig.savefig(PLOTS / "training_time.png", dpi=150)
        plt.close(fig)

    reward_rows = [row for row in rows if row.get("mean_reward") is not None]
    if reward_rows:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar([row["experiment"] for row in reward_rows],
               [row["mean_reward"] for row in reward_rows])
        ax.set_ylabel("Финальный mean_reward обучения")
        ax.set_title("Итоговая награда; шкалы различаются при смене весов награды")
        ax.tick_params(axis="x", labelrotation=15)
        fig.tight_layout()
        fig.savefig(PLOTS / "mean_reward.png", dpi=150)
        plt.close(fig)

    dist_rows = [row for row in rows if row.get("mean_final_distance") is not None]
    if dist_rows:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar([row["experiment"] for row in dist_rows],
               [row["mean_final_distance"] for row in dist_rows])
        ax.axhline(0.05, color="red", linestyle="--", label="порог успеха 0.05 м")
        ax.set_ylabel("Среднее итоговое расстояние, м")
        ax.set_title("Расстояние от кубика до цели")
        ax.legend()
        ax.tick_params(axis="x", labelrotation=15)
        fig.tight_layout()
        fig.savefig(PLOTS / "target_distance.png", dpi=150)
        plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    rows = collect_rows()
    write_experiments_csv(RESULTS / "experiments.csv", rows)
    write_markdown_table(rows, RESULTS / "summary_table.md")
    plot_results(rows)
    print((RESULTS / "summary_table.md").read_text(encoding="utf-8"))
    incomplete = [row["experiment"] for row in rows if row.get("status") != "completed"]
    if incomplete:
        print("Не завершены:", ", ".join(incomplete))
        print("Пустые поля означают отсутствие фактических данных, а не нулевой результат.")


if __name__ == "__main__":
    main()
