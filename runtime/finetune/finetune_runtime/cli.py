"""Dòng lệnh: `python run.py train|eval <task> <run_dir>` và `python run.py --list`.

main() trả về exit code thay vì gọi os._exit để test gọi được trong cùng tiến trình; chỉ run.py mới thoát cứng.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

from . import runner
from .files import RunFiles
from .protocol import STATUS_FILE
from .technique import Technique

USAGE = "Cách dùng: python run.py train|eval <task> <run_dir>  |  python run.py --list"
COMMANDS = {"train": runner.train, "eval": runner.golden}


def report_error(run_dir: Path, e: BaseException) -> None:
    """Ghi lý do lỗi vào status.json (giữ các khoá ghi trước đó như step, done, total) và in ra stderr."""
    tail = "".join(traceback.format_exception(e))[-3000:]
    if run_dir.is_dir():
        files = RunFiles(run_dir)
        prev = run_dir / STATUS_FILE
        if prev.exists():
            files.status_data = json.loads(prev.read_text("utf-8"))
        files.status("error", message=f"{type(e).__name__}: {e}", traceback=tail)
    print(tail, file=sys.stderr, flush=True)


def main(argv: list[str], techniques: dict[str, type[Technique]] | None = None) -> int:
    if argv == ["--list"]:
        from .techniques import TECHNIQUES

        for technique_id in sorted(TECHNIQUES):
            print(technique_id)
        return 0
    if len(argv) != 3 or argv[0] not in COMMANDS:
        print(USAGE, file=sys.stderr)
        return 2
    command, task_id, run_dir = argv[0], argv[1], Path(argv[2])
    try:  # BaseException: Ctrl-C / pkill -INT cũng phải ghi lại lý do dừng
        if techniques is None:
            from .techniques import TECHNIQUES

            techniques = TECHNIQUES
        if task_id not in techniques:
            raise ValueError(f"Runtime không có loại fine-tune \"{task_id}\". Có: {', '.join(sorted(techniques))}.")
        COMMANDS[command](techniques[task_id](), run_dir)
        return 0
    except BaseException as e:
        report_error(run_dir, e)
        return 1
