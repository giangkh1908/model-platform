"""render_chat.py: chuỗi sau chat template và các đoạn được tính loss (tokenizer giả, không cần torch)."""

from __future__ import annotations

import json

import render_chat
from test_runtime_chat_data import MESSAGES, FakeTokenizer


def spans_text(text: str, spans: list[list[int]]) -> list[str]:
    return [text[s:e] for s, e in spans]


def test_render_reports_learned_ranges() -> None:
    out = render_chat.render({"messages": MESSAGES}, FakeTokenizer())
    assert out["text"] == FakeTokenizer().apply_chat_template(MESSAGES)
    assert spans_text(out["text"], out["learned"]) == ["A1<|im_end|>", "A2<|im_end|>"]
    assert spans_text(out["text"], out["last_only"]) == ["A2<|im_end|>"]


def test_ranges_are_utf16_units() -> None:
    messages = [{"role": "user", "content": "😀"}, {"role": "assistant", "content": "ok"}]
    out = render_chat.render({"messages": messages}, FakeTokenizer())
    units = out["text"].encode("utf-16-le")
    start, end = out["learned"][0]
    assert units[start * 2:end * 2].decode("utf-16-le") == "ok<|im_end|>"


def test_main_prints_error_json_and_exit_code_1(monkeypatch, capsys) -> None:
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(json.dumps({"model_path": "x", "messages": []})))
    assert render_chat.main() == 1
    assert "error" in json.loads(capsys.readouterr().out)
