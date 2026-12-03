"""Xem trước một mẫu chat sau khi ghép chat template của model (chạy runtime/finetune/render_chat.py trong WSL)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ..config import FINETUNE_RUN, wsl_path
from ..core import q, wsl
from ..registry import REG
from .tasks import task_of

RENDER_SCRIPT = FINETUNE_RUN.rsplit("/", 1)[0] + "/render_chat.py"
TIMEOUT_SECONDS = 60


def render_chat(task_id: str, model_id: str, messages: list[dict]) -> dict:
    task = task_of(task_id)
    if task.sample_kind != "chat":
        raise ValueError(f"Loại \"{task.name}\" không có mẫu hội thoại để xem trước.")
    allowed = {m["id"] for m in task.base_models(REG.public())}
    if model_id not in allowed:
        raise ValueError(f"Model \"{model_id}\" không train được bằng {task.name}.")
    if not messages:
        raise ValueError("Mẫu hội thoại rỗng.")
    request = {"model_path": REG.require(model_id)["path"], "messages": messages}
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "request.json"
        file.write_text(json.dumps(request), "utf-8")
        _, out = wsl(f"{q(task.runtime_python)} {q(RENDER_SCRIPT)} < {q(wsl_path(file))}", TIMEOUT_SECONDS)
    # Thư viện có thể in cảnh báo ra stderr; kết quả là dòng JSON cuối cùng.
    lines = [line for line in out.splitlines() if line.startswith("{")]
    if not lines:
        raise ValueError(f"Không chạy được bước xem chat template: {out.strip()[-300:] or 'không có kết quả (quá thời gian?)'}")
    result = json.loads(lines[-1])
    if "error" in result:
        raise ValueError(f"Không render được chat template: {result['error']}")
    return {**result, "model": model_id}
