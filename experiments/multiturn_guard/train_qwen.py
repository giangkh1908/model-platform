"""Finetune Qwen làm guard trả đúng 1 token (0 / A–E), LoRA. Chạy trong WSL bằng venv decider (đã có torch, peft):

  ~/model-platform/runtimes/decider/.venv/bin/python train_qwen.py --data sft_qwen.jsonl --model <thư mục> --out <thư mục>

Mẫu = {"messages": [system (prompt guard), user (lịch sử + câu), assistant (1 token)]}, đúng prompt lúc chấm (run.py).
Loss chỉ tính trên token đáp án: lấy logit ở vị trí cuối prompt (logits_to_keep=1), không tính logit cả chuỗi (vocab
~250k x vài nghìn token sẽ tốn hơn 1 GB VRAM). Lưu bản đã gộp LoRA để vLLM serve thẳng.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_samples(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def as_ids(value) -> list[int]:
    """apply_chat_template trả list hoặc BatchEncoding tuỳ phiên bản transformers."""
    if isinstance(value, dict) or hasattr(value, "keys"):
        value = value["input_ids"]
    return list(value)


def encode(tok, sample: dict, max_len: int) -> tuple[list[int], int] | None:
    messages = sample["messages"]
    ids = as_ids(tok.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=True,
                                         enable_thinking=False))
    target = tok.encode(messages[-1]["content"], add_special_tokens=False)
    if len(target) != 1:
        raise ValueError(f"Đáp án phải đúng 1 token: {messages[-1]['content']!r} -> {target}")
    # Cắt đầu chuỗi là mất system prompt, cắt cuối là mất câu người dùng: bỏ hẳn mẫu quá dài.
    if len(ids) > max_len:
        return None
    return ids, target[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=3072)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="chỉ lấy N mẫu (chạy thử)")
    parser.add_argument("--no-save", action="store_true", help="chạy thử: không gộp / lưu model")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    encoded = [encode(tok, s, args.max_len) for s in load_samples(Path(args.data))]
    samples = [e for e in encoded if e is not None]
    print(f"{len(samples)} mẫu (bỏ {len(encoded) - len(samples)} mẫu dài hơn {args.max_len} token)", flush=True)
    if args.limit:
        samples = samples[:args.limit]

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, target_modules="all-linear",
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_micro = int(len(samples) * args.epochs)
    total_steps = math.ceil(total_micro / args.grad_accum)
    warmup = max(1, total_steps // 20)

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * progress))

    # Batch 1 + gradient accumulation: Qwen3.5 có lớp linear attention (trạng thái hồi quy), đệm chuỗi để ghép batch
    # dễ làm sai trạng thái, mà batch 1 cũng vừa VRAM 12 GB.
    model.train()
    order: list[int] = []
    step, micro, start = 0, 0, time.time()
    run_loss, run_acc, run_n = 0.0, 0.0, 0
    while micro < total_micro:
        if not order:
            order = list(range(len(samples)))
            random.shuffle(order)
        ids, target = samples[order.pop()]
        input_ids = torch.tensor([ids], device="cuda")
        logits = model(input_ids=input_ids, logits_to_keep=1).logits[:, -1].float()
        gold = torch.tensor([target], device="cuda")
        loss = torch.nn.functional.cross_entropy(logits, gold)
        (loss / args.grad_accum).backward()
        run_loss += loss.item()
        run_acc += float(logits.argmax(-1).item() == target)
        run_n += 1
        micro += 1
        if micro % args.grad_accum == 0 or micro == total_micro:
            for group in optim.param_groups:
                group["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % 5 == 0 or micro == total_micro:
                elapsed = time.time() - start
                print(f"bước {step}/{total_steps}  loss {run_loss / run_n:.4f}  acc {run_acc / run_n:.3f}  "
                      f"lr {lr_at(step):.2e}  {elapsed:.0f} s (còn ~{elapsed / micro * (total_micro - micro):.0f} s)",
                      flush=True)
                run_loss, run_acc, run_n = 0.0, 0.0, 0

    print(f"VRAM tối đa khi train: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    if args.no_save:
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("Gộp LoRA và lưu…", flush=True)
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    for name in ("chat_template.jinja", "generation_config.json", "preprocessor_config.json",
                 "video_preprocessor_config.json"):
        src = Path(args.model) / name
        if src.exists() and not (out / name).exists():
            shutil.copy(src, out / name)
    (out / "finetune_meta.json").write_text(json.dumps({**vars(args), "samples": len(samples)}, indent=1),
                                            encoding="utf-8")
    print(f"Đã lưu {out}", flush=True)


if __name__ == "__main__":
    main()
