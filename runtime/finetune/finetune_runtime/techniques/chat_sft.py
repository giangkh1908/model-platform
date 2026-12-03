"""SFT cho model chat bằng LoRA / QLoRA (transformers + peft, vòng train chung của runner.py, không dùng Trainer / trl).

Dòng train / val / golden: {"messages": [{role, content}...], ...}, kết thúc bằng assistant. Runtime dựng token bằng
chat template của chính model và chỉ tính loss trên lượt assistant (`train_on`). task_config chỉ để ghi lại.

Checkpoint: thư mục adapter PEFT + tokenizer + chat_sft_info.json (method, model gốc, tham số LoRA). Chấm golden: sinh
greedy cho từng model rồi so với đáp án bằng ROUGE-L / exact (finetune_runtime/chat_data.py).
"""

from __future__ import annotations

import math
import random
import shutil
from pathlib import Path

from .. import chat_data, lora
from ..files import RunFiles, write_json
from ..technique import Technique

INFO_FILE = "chat_sft_info.json"
DEFAULT_MAX_NEW_TOKENS = 512
GENERATE_BATCH = 4


class ChatSft(Technique):
    id = "chat_sft"

    def __init__(self) -> None:
        self.n_truncated = 0
        self.n_dropped = 0

    def load(self, path: str, config: dict, trainable: bool) -> None:
        from transformers import AutoTokenizer

        params = config.get("params") or {}
        self.params = params
        self.method = params.get("method", "lora")
        self.train_on = params.get("train_on", "all_assistant")
        self.max_length = int(params.get("max_length", 2048))
        self.eval_batch = int(params.get("eval_batch_size", 8))
        self.tok = AutoTokenizer.from_pretrained(path)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = lora.load_causal_lm(path, self.method, trainable,
                                         gradient_checkpointing=bool(params.get("gradient_checkpointing")))
        if trainable:
            self.model = lora.attach_lora(self.model, params)

    def expand(self, rows: list[dict]) -> list[dict]:
        out = []
        for row in rows:
            sample = chat_data.encode_sample(self.tok, row["messages"], self.train_on, self.max_length)
            if sample is None:
                self.n_dropped += 1
                continue
            self.n_truncated += sample["truncated"]
            out.append({"input_ids": sample["input_ids"], "labels": sample["labels"]})
        return out

    def enable_gradient_checkpointing(self) -> None:
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.config.use_cache = False

    def param_groups(self, lr: float, params: dict) -> list[dict]:
        return [{"params": [p for p in self.model.parameters() if p.requires_grad], "lr": lr}]

    # ------------------------------------------------------------ train / eval loss

    def _batch(self, rows: list[dict]) -> dict:
        """Pad động (bên phải) theo mẫu dài nhất của batch."""
        import torch

        size = max(len(r["input_ids"]) for r in rows)
        pad = self.tok.pad_token_id
        device = next(self.model.parameters()).device
        ids = [r["input_ids"] + [pad] * (size - len(r["input_ids"])) for r in rows]
        labels = [r["labels"] + [chat_data.IGNORE] * (size - len(r["labels"])) for r in rows]
        mask = [[1] * len(r["input_ids"]) + [0] * (size - len(r["input_ids"])) for r in rows]
        return {"input_ids": torch.tensor(ids, device=device), "labels": torch.tensor(labels, device=device),
                "attention_mask": torch.tensor(mask, device=device)}

    def loss(self, rows: list[dict], rng: random.Random):
        # HF tự dịch nhãn một vị trí và lấy trung bình CE trên các token có label != -100.
        return self.model(**self._batch(rows)).loss

    def evaluate(self, rows: list[dict]) -> dict:
        import torch

        order = sorted(rows, key=lambda r: len(r["input_ids"]))  # gom mẫu dài gần nhau, ít padding
        total, count = 0.0, 0
        with torch.inference_mode():
            for s in range(0, len(order), self.eval_batch):
                batch = self._batch(order[s:s + self.eval_batch])
                n = int((batch["labels"][:, 1:] != chat_data.IGNORE).sum())
                if n:
                    total += self.model(**batch).loss.item() * n
                    count += n
        loss = total / count if count else math.nan
        return {"loss": loss, "ppl": math.exp(min(loss, 20.0)) if count else math.nan}

    def finalize(self, val_rows: list[dict], params: dict) -> dict:
        return {"n_truncated": self.n_truncated, "n_dropped": self.n_dropped}

    def save(self, out_dir: Path, source_path: str) -> None:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        self.model.save_pretrained(str(out_dir))  # chỉ adapter
        self.tok.save_pretrained(str(out_dir))
        keys = ("lora_r", "lora_alpha", "lora_dropout", "target_modules")
        write_json(out_dir / INFO_FILE, {
            "method": self.method, "base_path": source_path, "max_length": self.max_length,
            "train_on": self.train_on, "eval_batch_size": self.eval_batch,
            "max_new_tokens": int(self.params.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)),
            "lora": {k: self.params[k] for k in keys if k in self.params}})

    # ------------------------------------------------------------ golden

    def _generate(self, model, tok, prompts: list[list[dict]], max_new_tokens: int) -> list[str]:
        import torch

        tok.padding_side = "left"  # sinh tiếp từ cuối prompt nên pad bên trái
        # enable_thinking=False: Qwen3 sinh dài phần <think> làm hết max_new_tokens và lệch với dữ liệu train (không có
        # phần suy nghĩ). Template không dùng biến này thì bỏ qua.
        texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                 for p in prompts]
        device = next(model.parameters()).device
        outputs = [""] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        with torch.inference_mode():
            for s in range(0, len(order), GENERATE_BATCH):
                idx = order[s:s + GENERATE_BATCH]
                enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
                for i, seq in zip(idx, gen):
                    outputs[i] = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return outputs

    def golden(self, rows: list[dict], targets: list[dict], files: RunFiles) -> dict:
        import gc

        import torch
        from transformers import AutoTokenizer

        # eval.json không mang tham số train: lấy cách nạp và độ dài sinh từ adapter đầu tiên (base nạp cùng cách để so công bằng).
        info = {}
        for t in targets:
            if t["kind"] == "adapter":
                info = lora.read_info(t["path"], INFO_FILE)
                break
        method = info.get("method", "lora")
        max_new = int(info.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
        pairs = [chat_data.split_prompt(r["messages"]) for r in rows]
        prompts = [p for p, _ in pairs]
        report_rows = [{"prompt": p, "reference": ref, "outputs": {}, "scores": {}} for p, ref in pairs]
        models = []
        for i, target in enumerate(targets):
            files.status("running", message=f"Đang chấm {target['name']} ({i + 1}/{len(targets)})…",
                         done=i, total=len(targets))
            if target["kind"] == "adapter":
                model = lora.load_adapter_for_eval(target["path"], INFO_FILE)
                tok = AutoTokenizer.from_pretrained(target["path"])
            else:
                model = lora.load_causal_lm(target["path"], method, trainable=False)
                tok = AutoTokenizer.from_pretrained(target["path"])
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            model.eval()
            outputs = self._generate(model, tok, prompts, max_new)
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            rouge, hits = [], []
            for row, (_, ref), out in zip(report_rows, pairs, outputs):
                r, e = chat_data.rouge_l(out, ref), chat_data.exact(out, ref)
                row["outputs"][target["key"]] = out
                row["scores"][target["key"]] = {"rouge_l": r, "exact": e}
                rouge.append(r)
                hits.append(e)
            n = len(rows)
            models.append({"key": target["key"], "name": target["name"], "kind": target["kind"],
                           "leaked": target.get("leaked", 0),
                           "summary": {"rouge_l": sum(rouge) / n if n else 0.0, "exact": sum(hits) / n if n else 0.0,
                                       "avg_words": sum(len(o.split()) for o in outputs) / n if n else 0.0, "n": n}})
        return {"task": self.id, "models": models, "rows": report_rows}
