"""Hằng số của runtime protocol (docs/runtime-protocol.md): phiên bản và tên file trong thư mục chạy."""

from __future__ import annotations

import json
from pathlib import Path

PROTOCOL_VERSION = 2  # bản cao nhất runtime này hiểu

# Lệnh train: platform ghi
JOB_FILE = "job.json"
TRAIN_FILE = "train.jsonl"
VAL_FILE = "val.jsonl"
# Lệnh eval: platform ghi eval.json + golden.jsonl, runtime ghi report.json
EVAL_FILE = "eval.json"
GOLDEN_FILE = "golden.jsonl"
REPORT_FILE = "report.json"
# Cả hai lệnh: runtime ghi
STATUS_FILE = "status.json"
METRICS_FILE = "metrics.jsonl"


def check_protocol(config: dict, source: str) -> None:
    """Từ chối bản mới hơn bản runtime hiểu. Thiếu khoá thì coi như bản hiện tại."""
    version = config.get("protocol", PROTOCOL_VERSION)
    if not isinstance(version, int) or version > PROTOCOL_VERSION:
        raise ValueError(f"{source}: protocol {version!r} chưa được hỗ trợ (runtime này hiểu tới bản {PROTOCOL_VERSION}). "
                         "Hãy cập nhật runtime/finetune của model-platform.")


def read_config(path: Path) -> dict:
    """Đọc job.json / eval.json và kiểm tra phiên bản protocol."""
    config = json.loads(path.read_text("utf-8"))
    check_protocol(config, path.name)
    return config
