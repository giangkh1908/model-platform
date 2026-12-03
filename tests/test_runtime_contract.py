"""Hợp đồng của lệnh eval qua cli.main, chạy cùng tiến trình với một kỹ thuật giả (không cần torch)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from finetune_runtime.cli import main
from finetune_runtime.files import RunFiles
from finetune_runtime.technique import Technique


class FakeTechnique(Technique):
    id = "fake"
    behavior = "ok"  # "ok" | "boom" | "interrupt"

    def load(self, path, config, trainable):
        raise NotImplementedError

    def enable_gradient_checkpointing(self):
        raise NotImplementedError

    def param_groups(self, lr, params):
        raise NotImplementedError

    def loss(self, rows, rng: random.Random):
        raise NotImplementedError

    def evaluate(self, rows):
        raise NotImplementedError

    def save(self, out_dir, source_path):
        raise NotImplementedError

    def golden(self, rows, targets, files: RunFiles):
        files.status("running", message="Đang chấm…", done=0, total=len(targets))
        if self.behavior == "boom":
            raise RuntimeError("hỏng")
        if self.behavior == "interrupt":
            raise KeyboardInterrupt
        return {"n": len(rows), "models": [t["key"] for t in targets]}


def make_dir(tmp_path: Path, config: dict | None = None) -> Path:
    if config is None:
        config = {"protocol": 2, "targets": [{"key": "a"}]}
    (tmp_path / "eval.json").write_text(json.dumps(config), "utf-8")
    (tmp_path / "golden.jsonl").write_text('{"x": 1}\n\n', "utf-8")
    return tmp_path


def status_of(folder: Path) -> dict:
    return json.loads((folder / "status.json").read_text("utf-8"))


def test_eval_runs(tmp_path) -> None:
    d = make_dir(tmp_path)
    assert main(["eval", "fake", str(d)], {"fake": FakeTechnique}) == 0
    assert json.loads((d / "report.json").read_text("utf-8")) == {"n": 1, "models": ["a"]}
    status = status_of(d)
    assert status["state"] == "done"
    assert status["message"] == "Đã chấm xong."
    for key in ("started_at", "updated_at", "done", "total"):
        assert key in status


def test_protocol_3_rejected(tmp_path) -> None:
    d = make_dir(tmp_path, {"protocol": 3, "targets": []})
    assert main(["eval", "fake", str(d)], {"fake": FakeTechnique}) == 1
    status = status_of(d)
    assert status["state"] == "error"
    assert "protocol 3" in status["message"]
    assert "traceback" in status
    assert not (d / "report.json").exists()


def test_missing_protocol_accepted(tmp_path) -> None:
    d = make_dir(tmp_path, {"targets": [{"key": "a"}]})
    assert main(["eval", "fake", str(d)], {"fake": FakeTechnique}) == 0


def test_unknown_task(tmp_path) -> None:
    d = make_dir(tmp_path)
    assert main(["eval", "khac", str(d)], {"fake": FakeTechnique}) == 1
    status = status_of(d)
    assert status["state"] == "error"
    assert "fake" in status["message"]


def test_golden_error_keeps_previous_status(tmp_path) -> None:
    d = make_dir(tmp_path)

    class Boom(FakeTechnique):
        behavior = "boom"

    assert main(["eval", "fake", str(d)], {"fake": Boom}) == 1
    status = status_of(d)
    assert status["state"] == "error"
    assert status["message"] == "RuntimeError: hỏng"
    assert status["done"] == 0
    assert status["total"] == 1


def test_keyboard_interrupt_reports_error(tmp_path) -> None:
    d = make_dir(tmp_path)

    class Interrupted(FakeTechnique):
        behavior = "interrupt"

    assert main(["eval", "fake", str(d)], {"fake": Interrupted}) == 1
    assert status_of(d)["state"] == "error"


def test_syntax_errors_return_2() -> None:
    assert main([]) == 2
    assert main(["foo", "fake", "x"]) == 2


def test_abstract_methods_required() -> None:
    class Incomplete(Technique):
        id = "incomplete"

        def load(self, path, config, trainable):
            raise NotImplementedError

    with pytest.raises(TypeError):
        Incomplete()  # type: ignore[abstract]
