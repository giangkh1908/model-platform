"""Xem trước chat template: kiểm tra đầu vào và cách đọc kết quả từ WSL (WSL được giả)."""

import json

import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend.finetune import render

MODELS = [{"id": "qwen", "runtime": "vllm", "status": "ready", "path": "/m/qwen", "mode": "chat"}]


class FakeReg:
    def public(self):
        return MODELS

    def require(self, mid):
        return next(m for m in MODELS if m["id"] == mid)


@pytest.fixture
def fake_wsl(monkeypatch):
    monkeypatch.setattr(render, "REG", FakeReg())
    calls = []

    def run(script, timeout=30):
        calls.append(script)
        return 0, "cảnh báo từ transformers\n" + json.dumps(run.result) + "\n"

    run.result = {"text": "T", "learned": [[0, 1]], "last_only": [[0, 1]]}
    monkeypatch.setattr(render, "wsl", run)
    return run, calls


MESSAGES = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]


def test_render_returns_last_json_line(fake_wsl):
    _, calls = fake_wsl
    out = render.render_chat("chat_sft", "qwen", MESSAGES)
    assert out == {"text": "T", "learned": [[0, 1]], "last_only": [[0, 1]], "model": "qwen"}
    assert "render_chat.py" in calls[0]


def test_render_errors(fake_wsl):
    run, _ = fake_wsl
    with pytest.raises(ValueError, match="không train được"):
        render.render_chat("chat_sft", "khac", MESSAGES)
    with pytest.raises(ValueError, match="không có mẫu hội thoại"):
        render.render_chat("decider", "qwen", MESSAGES)
    run.result = {"error": "OSError: thiếu tokenizer"}
    with pytest.raises(ValueError, match="thiếu tokenizer"):
        render.render_chat("chat_sft", "qwen", MESSAGES)


def test_render_api_maps_value_error_to_400(fake_wsl):
    client = TestClient(app, headers={"origin": "http://127.0.0.1:8100"})
    ok = client.post("/api/finetune/render", json={"task": "chat_sft", "model": "qwen", "messages": MESSAGES})
    assert ok.status_code == 200 and ok.json()["model"] == "qwen"
    bad = client.post("/api/finetune/render", json={"task": "chat_sft", "model": "nope", "messages": MESSAGES})
    assert bad.status_code == 400
