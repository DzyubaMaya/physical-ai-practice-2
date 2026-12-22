"""TEST-05: выбор последнего чекпоинта по максимальному номеру."""

from pathlib import Path

from metrics import find_latest_checkpoint


def test_latest_checkpoint_has_max_index(tmp_path: Path):
    (tmp_path / "model_50.pt").write_bytes(b"a")
    (tmp_path / "model_1000.pt").write_bytes(b"b")
    (tmp_path / "model_500.pt").write_bytes(b"c")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    latest = find_latest_checkpoint(tmp_path)
    assert latest is not None
    assert latest.name == "model_1000.pt"


def test_missing_checkpoint_returns_none(tmp_path: Path):
    assert find_latest_checkpoint(tmp_path) is None
