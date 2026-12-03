"""Xem một mẫu chat_sft sau khi ghép chat template của model, và đoạn nào được tính loss (trang Build gọi trong WSL).

  echo '{"model_path": "...", "messages": [...]}' | python render_chat.py

In ra một dòng JSON {"text", "learned", "last_only"}; các đoạn là [start, end) theo đơn vị UTF-16 (như String.slice của JS).
Lỗi thì in {"error": "..."} và thoát mã 1.
"""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from finetune_runtime.chat_data import render_spans  # noqa: E402


def utf16_index(text: str, index: int) -> int:
    """Vị trí ký tự Unicode -> đơn vị UTF-16 (ký tự ngoài BMP, vd. emoji, chiếm 2)."""
    return len(text[:index].encode("utf-16-le")) // 2


def render(request: dict, tokenizer=None) -> dict:
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Thiếu messages.")
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(request["model_path"])
    out = render_spans(tokenizer, messages)
    text = out["text"]
    for key in ("learned", "last_only"):
        out[key] = [[utf16_index(text, s), utf16_index(text, e)] for s, e in out[key]]
    return out


def main() -> int:
    try:
        print(json.dumps(render(json.load(sys.stdin))))
    except Exception as e:  # noqa: BLE001 — mọi lỗi (thiếu model, template…) đều báo lại cho platform dạng JSON
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
