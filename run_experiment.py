"""Автоматизированный запуск одного эксперимента или всей серии.

Примеры:
    python3 run_experiment.py --name baseline
    python3 run_experiment.py --name box_target_strong
    python3 run_experiment.py --all
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

from experiments import (
    EXPERIMENT_ORDER,
    EXPERIMENTS,
    code_change_text,
    resolved_config,
    train_cli_args,
    validate_all_experiments,
)
from metrics import find_latest_checkpoint, load_json, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Запуск экспериментов PandaPickCube")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--name", choices=EXPERIMENT_ORDER, help="Имя одного эксперимента")
    group.add_argument("--all", action="store_true", help="Запустить все пять экспериментов")
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--force", action="store_true",
                        help="Повторно запускать уже завершённые эксперименты")
    parser.add_argument("--skip_eval", action="store_true")
    return parser.parse_args()


def run_logged(cmd: list[str], log_path: Path) -> None:
    print(shlex.join(cmd), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            handle.write(line)
            handle.flush()
            lowered = line.lower()
            if any(token in lowered for token in (
                "learning iteration", "mean reward", "error", "traceback",
                "завершено", "success rate", "чекпоинт", "начинаю обучение",
            )):
                print(line.rstrip(), flush=True)
        code = process.wait()
    if code != 0:
        tail = "".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines(True)[-40:])
        print(tail, flush=True)
        raise subprocess.CalledProcessError(code, cmd)


def copy_evidence(name: str) -> Path:
    import shutil

    src = Path("logs") / name
    dst = Path("results") / "evidence" / name
    dst.mkdir(parents=True, exist_ok=True)
    names = [
        "config.json",
        "command.txt",
        "train.log",
        "training_metrics.csv",
        "inference.log",
        "inference_metrics.json",
        "summary.json",
        "run_settings.json",
        "training_summary.json",
        "video.mp4",
        "behavior.md",
    ]
    for filename in names:
        path = src / filename
        if path.is_file():
            shutil.copy2(path, dst / filename)
    for event in src.glob("events.out.tfevents.*"):
        shutil.copy2(event, dst / event.name)
    return dst


def merge_summary(name: str, num_envs: int | None) -> dict:
    log_dir = Path("logs") / name
    train_summary = load_json(log_dir / "training_summary.json")
    inference = load_json(log_dir / "inference_metrics.json")
    cfg = resolved_config(name, num_envs=num_envs)
    changed = None if name == "baseline" else next(iter(EXPERIMENTS[name]))
    payload = {
        "experiment": name,
        "parameter": "—" if name == "baseline" else changed,
        "default_value": None if name == "baseline" else resolved_config("baseline").get(changed),
        "experiment_value": None if name == "baseline" else cfg.get(changed),
        "code_change": code_change_text(name),
        "mean_reward": train_summary.get("mean_reward"),
        "training_time_sec": train_summary.get("training_time_sec") or train_summary.get("training_seconds"),
        "successful_episodes": inference.get("successful_episodes"),
        "total_episodes": inference.get("episodes"),
        "success_rate": inference.get("success_rate"),
        "mean_final_distance": inference.get("mean_final_distance"),
        "status": "completed" if train_summary.get("status") == "completed" and inference else train_summary.get("status", "incomplete"),
        "num_envs": train_summary.get("num_envs") or num_envs,
        "max_iters": cfg["max_iters"],
        "learning_rate": train_summary.get("learning_rate") or cfg["learning_rate"],
        "reward_scales": train_summary.get("reward_scales"),
    }
    write_json(log_dir / "summary.json", payload)
    return payload


def run_one(name: str, args: argparse.Namespace) -> None:
    validate_all_experiments()
    log_dir = Path("logs") / name
    log_dir.mkdir(parents=True, exist_ok=True)
    Path("results/evidence", name).mkdir(parents=True, exist_ok=True)

    summary = load_json(log_dir / "summary.json")
    if summary.get("status") == "completed" and not args.force:
        print(f"{name}: уже завершён, повторный запуск пропущен. Используйте --force для перезаписи.")
        copy_evidence(name)
        return

    train_cmd = [sys.executable, "-u", "train.py", *train_cli_args(name, num_envs=args.num_envs, seed=args.seed)]
    if args.device:
        train_cmd.extend(["--device", args.device])
    if args.force:
        train_cmd.append("--force")

    train_summary = load_json(log_dir / "training_summary.json")
    training_done = train_summary.get("status") == "completed" and not args.force
    if not training_done:
        latest = find_latest_checkpoint(log_dir)
        if latest is not None and not args.force:
            train_cmd.extend(["--resume", str(latest)])
        with (log_dir / "command.txt").open("a", encoding="utf-8") as handle:
            handle.write(shlex.join(train_cmd) + "\n")
        # train.py сам пишет logs/<name>/train.log; здесь сохраняем консольный дубль запуска.
        run_logged(train_cmd, log_dir / "train_stdout.log")
    else:
        print(f"{name}: обучение уже завершено")

    if args.skip_eval:
        merge_summary(name, args.num_envs)
        copy_evidence(name)
        return

    checkpoint = find_latest_checkpoint(log_dir)
    if checkpoint is None:
        raise RuntimeError(f"{name}: после обучения нет чекпоинта")

    if not (log_dir / "inference_metrics.json").is_file() or args.force:
        eval_cmd = [
            sys.executable, "-u", "evaluate.py",
            "--checkpoint", str(checkpoint),
            "--experiment", name,
            "--episodes", "10",
            "--seed", "42",
            "--preview-episodes", "2",
            "--output-dir", str(log_dir),
        ]
        if args.device:
            eval_cmd.extend(["--device", args.device])
        with (log_dir / "command.txt").open("a", encoding="utf-8") as handle:
            handle.write(shlex.join(eval_cmd) + "\n")
        run_logged(eval_cmd, log_dir / "inference.log")
    else:
        print(f"{name}: инференс уже завершён")

    payload = merge_summary(name, args.num_envs)
    copy_evidence(name)

    if name == "baseline" and payload.get("success_rate") == 0:
        print(
            "Внимание: SR baseline = 0. До остальных экспериментов проверьте "
            "чекпоинт, версии библиотек, архитектуру политики и расчёт расстояния."
        )


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    names = list(EXPERIMENT_ORDER) if args.all else [args.name]
    if args.all:
        # Сначала baseline, затем остальные независимые запуски.
        names = list(EXPERIMENT_ORDER)
    for name in names:
        print("=" * 60)
        print(f"Эксперимент: {name}")
        print("=" * 60)
        try:
            run_one(name, args)
        except Exception as exc:
            write_json(Path("logs") / name / "summary.json", {
                "experiment": name,
                "status": "failed",
                "error": str(exc),
            })
            copy_evidence(name)
            raise
    subprocess.run([sys.executable, "summarize.py"], check=False)


if __name__ == "__main__":
    main()
