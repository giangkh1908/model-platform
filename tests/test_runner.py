"""Cấp phát cổng và chọn model đích khi chạy nhiều model (không cần WSL: health / popen_wsl / wsl được giả)."""

import pytest

from backend import runner
from backend.config import MODEL_PORTS, model_url


class FakeProc:
    stdout = None

    def poll(self):
        return None

    def wait(self):
        return 0

    def kill(self):
        pass


@pytest.fixture
def server(monkeypatch):
    """Server mới, `up` là tập cổng đang trả lời /health."""
    up: set[int] = set()
    listening: set[int] = set()  # có tiến trình nghe nhưng /health chưa trả lời
    monkeypatch.setattr(runner, "health", lambda url: {} if int(url.rsplit(":", 1)[1]) in up else None)
    monkeypatch.setattr(runner, "model_of_url", lambda url, h=None: f"ext-{url.rsplit(':', 1)[1]}")
    monkeypatch.setattr(runner, "port_in_use", lambda port: port in up or port in listening)
    monkeypatch.setattr(runner, "wsl", lambda script, timeout=30: (0, ""))
    monkeypatch.setattr(runner, "popen_wsl", lambda script: FakeProc())
    monkeypatch.setattr(runner, "runtime_ready", lambda rt: (True, ""))
    monkeypatch.setattr(runner, "update_model", lambda mid, opt=None, mode=None: None)
    monkeypatch.setattr(runner.threading.Thread, "start", lambda self: None)
    srv = runner.Server()
    srv.up = up
    srv.listening = listening
    return srv


def fake_model(monkeypatch, mid):
    m = {"id": mid, "status": "ready", "runtime": "llamacpp", "path": "/p", "file": "f.gguf", "options": {}}
    monkeypatch.setattr(runner.REG, "require", lambda x: m)
    monkeypatch.setattr(runner.REG, "get", lambda x: m)
    return m


def test_start_uses_first_free_port_and_skips_busy(server, monkeypatch):
    fake_model(monkeypatch, "a")
    server.up.add(MODEL_PORTS.start)  # cổng đầu bị tiến trình ngoài chiếm
    server.start("a")
    assert server.managed["a"].port == MODEL_PORTS.start + 1


def test_second_model_does_not_stop_first(server, monkeypatch):
    fake_model(monkeypatch, "a")
    server.start("a")
    fake_model(monkeypatch, "b")
    server.start("b")
    assert {i.mid: i.port for i in server.managed.values()} == {"a": MODEL_PORTS.start, "b": MODEL_PORTS.start + 1}


def test_start_skips_listening_port_without_health(server, monkeypatch):
    fake_model(monkeypatch, "a")
    server.listening.add(MODEL_PORTS.start)
    server.start("a")
    assert server.managed["a"].port == MODEL_PORTS.start + 1


def test_no_free_port(server, monkeypatch):
    fake_model(monkeypatch, "a")
    server.up.update(MODEL_PORTS)
    with pytest.raises(ValueError, match="hết cổng"):
        server.start("a")


def test_url_of(server):
    with pytest.raises(ValueError, match="Chưa có model"):
        server.url_of(None)
    server.up.add(MODEL_PORTS.start)
    assert server.url_of(None) == model_url(MODEL_PORTS.start)
    server.up.add(MODEL_PORTS.start + 1)
    with pytest.raises(ValueError, match="nhiều model"):
        server.url_of(None)
    assert server.url_of("ext-8001") == model_url(MODEL_PORTS.start + 1)
    with pytest.raises(ValueError, match="chưa chạy"):
        server.url_of("khong-co")


def test_stop_only_target(server, monkeypatch):
    fake_model(monkeypatch, "a")
    server.start("a")
    fake_model(monkeypatch, "b")
    server.start("b")
    server.stop("a")
    assert list(server.managed) == ["b"]
