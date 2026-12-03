"""Interface mỗi kỹ thuật fine-tune phải cài đặt.

Vòng train, lịch learning rate, eval định kỳ, giữ checkpoint tốt nhất, ghi status.json / metrics.jsonl nằm ở runner.py
và dùng chung. Kỹ thuật mới = một file techniques/<id>.py chứa lớp con của Technique + một dòng trong techniques/__init__.py.
Thư viện nặng (torch…) import bên trong hàm để `run.py --list` và test chạy được trên máy không có GPU.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .files import RunFiles


class Technique(ABC):
    id: str  # tên trong lệnh `run.py train <id> …`, trùng `task` bên model-platform
    model: Any = None  # nn.Module đang train; runner gọi .train() / .eval() / .named_parameters()

    @abstractmethod
    def load(self, path: str, config: dict, trainable: bool) -> None:
        """Nạp model từ `path` (model gốc hoặc checkpoint) lên GPU. `config` là job.json (hoặc {task_config, params} khi chấm)."""

    def expand(self, rows: list[dict]) -> list[dict]:
        """Dòng của train.jsonl / val.jsonl -> mẫu train (vd. một câu thành mẫu intent + mẫu từng gate).
        Gọi sau `load`. Mặc định: mỗi dòng là một mẫu."""
        return rows

    @abstractmethod
    def enable_gradient_checkpointing(self) -> None:
        """Bật khi params.gradient_checkpointing."""

    @abstractmethod
    def param_groups(self, lr: float, params: dict) -> list[dict]:
        """Nhóm tham số cho AdamW (vd. head học với lr khác)."""

    @abstractmethod
    def loss(self, rows: list[dict], rng: random.Random) -> Any:
        """Loss trung bình của một micro-batch (tensor có grad)."""

    @abstractmethod
    def evaluate(self, rows: list[dict]) -> dict:
        """Chỉ số trên val; bắt buộc có khoá "loss" (dùng để chọn checkpoint tốt nhất)."""

    def finalize(self, val_rows: list[dict], params: dict) -> dict:
        """Sau train, trên checkpoint tốt nhất: hiệu chỉnh, chọn ngưỡng… Trả về tóm tắt ghi vào dòng "final"."""
        return {}

    @abstractmethod
    def save(self, out_dir: Path, source_path: str) -> None:
        """Lưu checkpoint vào output_dir của job."""

    @abstractmethod
    def golden(self, rows: list[dict], targets: list[dict], files: RunFiles) -> dict:
        """Chấm từng model trong `targets` trên `rows`; trả về báo cáo (JSON) mà giao diện của loại này biết vẽ."""

    # Giữ bản sao tham số đang train để quay lại checkpoint tốt nhất mà không phải ghi đĩa mỗi lần eval.
    def snapshot(self) -> dict:
        return {k: v.detach().to("cpu", copy=True) for k, v in self.model.named_parameters() if v.requires_grad}

    def restore(self, state: dict) -> None:
        params = dict(self.model.named_parameters())
        for k, v in state.items():
            params[k].data.copy_(v.to(params[k].device))
