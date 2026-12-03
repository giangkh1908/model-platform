"""File của một lần chạy (job train hoặc lần chấm golden): đọc jsonl, ghi status.json và metrics.jsonl."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .protocol import METRICS_FILE, STATUS_FILE


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, data) -> None:
    # Ghi file tạm rồi đổi tên: platform đọc status.json bất cứ lúc nào, không được thấy file ghi dở.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
    tmp.replace(path)


class RunFiles:
    """Thư mục của một lần chạy: status.json (ghi đè, giữ khoá cũ) và metrics.jsonl (chỉ ghi thêm)."""

    def __init__(self, folder: Path) -> None:
        self.dir = folder
        self.status_data: dict = {"state": "starting", "started_at": time.time()}
        self.metrics_file = folder / METRICS_FILE

    def status(self, state: str, **extra) -> None:
        self.status_data.update(state=state, updated_at=time.time(), **extra)
        write_json(self.dir / STATUS_FILE, self.status_data)

    def metric(self, kind: str, **values) -> None:
        row = {"kind": kind, "time": time.time(), **values}
        with open(self.metrics_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
