"""Chạy run.py như model-platform làm (tiến trình riêng, cwd khác thư mục của run.py), kiểm tra bằng hộp đen."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parent.parent / "runtime" / "finetune" / "run.py"


def run_cli(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(RUN), *args], cwd=cwd, capture_output=True, text=True)


def test_list_prints_techniques(tmp_path: Path) -> None:
    result = run_cli(tmp_path, "--list")
    assert result.returncode == 0
    assert "decider" in result.stdout.split()


def test_no_arguments_is_usage_error(tmp_path: Path) -> None:
    result = run_cli(tmp_path)
    assert result.returncode == 2


def test_unknown_task_writes_error_status(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    result = run_cli(tmp_path, "eval", "khong_co", str(run_dir))
    assert result.returncode == 1
    status = json.loads((run_dir / "status.json").read_text("utf-8"))
    assert status["state"] == "error"
    assert "decider" in status["message"]
