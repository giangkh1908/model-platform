"""Vòng train chung chạy thật với một mô hình tuyến tính nhỏ; tự bỏ qua nếu không có torch."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from finetune_runtime.cli import main  # noqa: E402
from finetune_runtime.files import RunFiles, read_jsonl  # noqa: E402
from finetune_runtime.technique import Technique  # noqa: E402


class LinearTechnique(Technique):
    id = "linear"

    def __init__(self) -> None:
        self.gc_enabled = False

    def load(self, path, config, trainable):
        torch.manual_seed(0)
        self.model = torch.nn.Linear(1, 1)

    def enable_gradient_checkpointing(self):
        self.gc_enabled = True

    def param_groups(self, lr, params):
        return [{"params": list(self.model.parameters()), "lr": lr}]

    def _batch(self, rows):
        x = torch.tensor([[r["x"]] for r in rows], dtype=torch.float32)
        return x, 2 * x

    def loss(self, rows, rng):
        x, y = self._batch(rows)
        return torch.nn.functional.mse_loss(self.model(x), y)

    def evaluate(self, rows):
        with torch.no_grad():
            x, y = self._batch(rows)
            return {"loss": float(torch.nn.functional.mse_loss(self.model(x), y)), "acc": 1.0}

    def finalize(self, val_rows, params):
        return {"threshold": 0.5}

    def save(self, out_dir, source_path):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "model.txt").write_text("ok", "utf-8")

    def golden(self, rows, targets, files: RunFiles):
        return {}


def test_train_loop(tmp_path: Path, monkeypatch) -> None:
    def write_rows(name: str, n: int) -> None:
        (tmp_path / name).write_text("".join(json.dumps({"x": i / n}) + "\n" for i in range(n)), "utf-8")

    write_rows("train.jsonl", 8)
    write_rows("val.jsonl", 4)
    job = {
        "protocol": 2, "id": "t", "task": "linear", "base_path": "base", "output_dir": str(tmp_path / "out"),
        "params": {"lr": 0.05, "epochs": 2, "batch_size": 2, "grad_accum": 1, "eval_every": 0, "warmup_ratio": 0.0,
                   "weight_decay": 0.0, "max_grad_norm": 1.0, "log_every": 1, "seed": 0, "gradient_checkpointing": True},
        "task_config": {},
    }
    (tmp_path / "job.json").write_text(json.dumps(job), "utf-8")

    states: list[str] = []
    original = RunFiles.status

    def recording_status(self, state, **extra):
        states.append(state)
        original(self, state, **extra)

    monkeypatch.setattr(RunFiles, "status", recording_status)
    instances: list[LinearTechnique] = []

    class Tracked(LinearTechnique):
        def __init__(self) -> None:
            super().__init__()
            instances.append(self)

    assert main(["train", "linear", str(tmp_path)], {"linear": Tracked}) == 0

    rows = read_jsonl(tmp_path / "metrics.jsonl")
    start = rows[0]
    assert start["kind"] == "start"
    assert set(start) == {"kind", "time", "total_steps", "steps_per_epoch", "n_train", "n_val"}
    assert start["total_steps"] == 8

    evals = [r for r in rows if r["kind"] == "eval"]
    assert [r["step"] for r in evals] == [0, 4, 8]
    assert all({"step", "epoch", "best", "loss", "acc"} <= set(r) for r in evals)
    assert evals[0]["best"] is True

    trains = [r for r in rows if r["kind"] == "train"]
    assert len(trains) == 8
    expected = {"kind", "time", "step", "epoch", "loss", "lr", "grad_norm", "samples_per_s", "vram_gb"}
    assert all(set(r) == expected for r in trains)

    final = rows[-1]
    assert final["kind"] == "final"
    for key in ("best_step", "best_eval_loss", "train_seconds", "threshold"):
        assert key in final

    assert states[0] == "loading"
    assert states[-1] == "done"
    positions = [states.index(s) for s in ("training", "evaluating", "finalizing", "saving")]
    assert positions == sorted(positions)

    status = json.loads((tmp_path / "status.json").read_text("utf-8"))
    assert status["eta"] == 0
    assert (tmp_path / "out" / "model.txt").exists()
    assert instances[0].gc_enabled is True
