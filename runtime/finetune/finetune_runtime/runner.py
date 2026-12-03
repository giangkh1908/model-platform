"""Vòng train chung và runner chấm golden: lịch learning rate, eval định kỳ, giữ checkpoint tốt nhất (eval loss thấp nhất),
ghi metrics.jsonl / status.json. Mỗi kỹ thuật chỉ cài đặt `Technique` (technique.py); giao thức file ở docs/runtime-protocol.md.
Dừng: platform gửi SIGINT (rồi SIGKILL), dừng ngay, không lưu checkpoint.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

from .files import RunFiles, read_jsonl, write_json
from .protocol import EVAL_FILE, GOLDEN_FILE, JOB_FILE, REPORT_FILE, TRAIN_FILE, VAL_FILE, read_config
from .technique import Technique


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Warmup tuyến tính rồi giảm theo cosine về 10%."""
    if warmup and step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def vram_gb() -> float:
    import torch

    return round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else 0.0


def train(technique: Technique, job_dir: Path) -> None:
    import torch

    files = RunFiles(job_dir)
    cfg = read_config(job_dir / JOB_FILE)
    p = cfg["params"]
    random.seed(p["seed"])
    torch.manual_seed(p["seed"])
    rng = random.Random(p["seed"])
    files.status("loading", message="Đang nạp model…")
    technique.load(cfg["base_path"], cfg, trainable=True)
    train_rows = technique.expand(read_jsonl(job_dir / TRAIN_FILE))
    val_rows = technique.expand(read_jsonl(job_dir / VAL_FILE))
    if p.get("gradient_checkpointing"):
        technique.enable_gradient_checkpointing()
    technique.model.train()

    bs, accum = p["batch_size"], p["grad_accum"]
    steps_per_epoch = math.ceil(len(train_rows) / (bs * accum))
    total = steps_per_epoch * p["epochs"]
    warmup = round(total * p["warmup_ratio"])
    eval_every = p["eval_every"] or steps_per_epoch
    opt = torch.optim.AdamW(technique.param_groups(p["lr"], p), weight_decay=p["weight_decay"])
    base_lrs = [g["lr"] for g in opt.param_groups]

    def set_lr(step: int) -> float:
        f = lr_factor(step, total, warmup)
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * f
        return opt.param_groups[0]["lr"]

    best = {"loss": math.inf, "step": 0, "state": None}

    def run_eval(step: int, epoch: float) -> None:
        files.status("evaluating", step=step, message="Đang chấm val…")
        technique.model.eval()
        m = technique.evaluate(val_rows)
        technique.model.train()
        improved = m["loss"] < best["loss"]
        if improved:
            best.update(loss=m["loss"], step=step, state=technique.snapshot())
        files.metric("eval", step=step, epoch=round(epoch, 3), best=improved, **m)

    files.status("training", step=0, total_steps=total, steps_per_epoch=steps_per_epoch, message="Chấm val trước khi train…")
    files.metric("start", total_steps=total, steps_per_epoch=steps_per_epoch, n_train=len(train_rows), n_val=len(val_rows))
    run_eval(0, 0.0)

    step = 0
    t0 = time.time()
    window = {"loss": 0.0, "n": 0, "samples": 0, "t": time.time()}
    for epoch in range(p["epochs"]):
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        batches = [[train_rows[i] for i in order[s:s + bs]] for s in range(0, len(order), bs)]
        for i, batch in enumerate(batches):
            loss = technique.loss(batch, rng)
            (loss / accum).backward()
            window["loss"] += loss.item()
            window["n"] += 1
            window["samples"] += len(batch)
            if (i + 1) % accum and i + 1 != len(batches):
                continue
            lr = set_lr(step)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [q for g in opt.param_groups for q in g["params"]], p["max_grad_norm"]).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            ep = epoch + (i + 1) / len(batches)
            if step % p["log_every"] == 0 or step == total:
                now = time.time()
                elapsed = now - t0
                files.metric("train", step=step, epoch=round(ep, 3), loss=window["loss"] / window["n"], lr=lr,
                             grad_norm=round(grad_norm, 4), samples_per_s=round(window["samples"] / (now - window["t"]), 2),
                             vram_gb=vram_gb())
                window = {"loss": 0.0, "n": 0, "samples": 0, "t": now}
                files.status("training", step=step, epoch=round(ep, 3),
                             eta=elapsed / step * (total - step), message=f"Epoch {epoch + 1}/{p['epochs']}")
            if step % eval_every == 0 or step == total:
                run_eval(step, ep)

    if best["step"] != step and best["state"] is not None:
        technique.restore(best["state"])
    files.status("finalizing", step=step, message=f"Hiệu chỉnh trên val (checkpoint bước {best['step']})…")
    technique.model.eval()
    summary = technique.finalize(val_rows, p)
    files.status("saving", message="Đang lưu checkpoint…")
    technique.save(Path(cfg["output_dir"]), cfg["base_path"])
    files.metric("final", best_step=best["step"], best_eval_loss=best["loss"],
                 train_seconds=round(time.time() - t0), **summary)
    files.status("done", step=step, eta=0, message=f"Đã lưu checkpoint tốt nhất (bước {best['step']}).")


def golden(technique: Technique, eval_dir: Path) -> None:
    files = RunFiles(eval_dir)
    eval_cfg = read_config(eval_dir / EVAL_FILE)
    rows = read_jsonl(eval_dir / GOLDEN_FILE)
    report = technique.golden(rows, eval_cfg["targets"], files)
    write_json(eval_dir / REPORT_FILE, report)
    files.status("done", message="Đã chấm xong.")
