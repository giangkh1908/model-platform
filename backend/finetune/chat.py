"""Fine-tune model chat bằng LoRA / QLoRA (SFT): học trả lời theo các hội thoại mẫu, tuỳ chọn có system prompt chung.

Mẫu chuẩn là dạng `chat` (formats.py). Runtime (runtime/finetune) dựng prompt bằng chat template của model gốc.
"""

from __future__ import annotations

from ..config import CHAT_PY
from ..registry import REG, mode_of
from .base import FinetuneTask, Param
from .data import norm_text
from .formats import CHAT_FORMATS
from .prompts import ref_title, resolve_ref


class ChatSftTask(FinetuneTask):
    id = "chat_sft"
    name = "Chat SFT (LoRA / QLoRA)"
    description = ("Dạy model chat trả lời theo các hội thoại mẫu (giọng điệu, kiến thức riêng, định dạng câu trả lời). "
                   "Chỉ train một adapter LoRA nhỏ, model gốc giữ nguyên.")
    runtime_python = CHAT_PY
    sample_kind = "chat"
    formats = CHAT_FORMATS
    spec_ref_keys = ("system",)
    params = (
        Param("method", "Cách train", "lora", hint="LoRA giữ model gốc ở 16-bit (model tới khoảng 4B vừa GPU 12 GB). "
              "QLoRA nạp model gốc ở 4-bit nên tốn ít VRAM hơn nhiều, chậm hơn một chút; cần cài bitsandbytes.",
              kind="select", choices=("qlora", "lora")),
        Param("lora_r", "LoRA rank", 16, 4, 128, 4, "Số chiều của adapter. Lớn hơn học được nhiều hơn nhưng tốn VRAM hơn.", advanced=True),
        Param("lora_alpha", "LoRA alpha", 32, 1, 256, 1, "Độ mạnh của adapter, thường gấp đôi rank.", advanced=True),
        Param("lora_dropout", "LoRA dropout", 0.05, 0, 0.5, 0.01, "Giảm overfit khi dữ liệu ít.", advanced=True),
        Param("target_modules", "Lớp gắn LoRA", "all_linear",
              hint="all_linear: mọi lớp tuyến tính (học tốt hơn, tốn hơn); attention: chỉ các lớp attention (nhẹ hơn).",
              kind="select", advanced=True, choices=("all_linear", "attention")),
        Param("max_length", "Độ dài tối đa (token)", 2048, 256, 8192, 256,
              "Mẫu dài hơn bị cắt bớt phần cuối; số mẫu bị cắt ghi ở chỉ số cuối job.", advanced=True),
        Param("train_on", "Tính loss trên", "all_assistant",
              hint="all_assistant: mọi lượt assistant trong hội thoại; last_assistant: chỉ câu trả lời cuối "
                   "(các lượt trước chỉ làm ngữ cảnh).",
              kind="select", choices=("all_assistant", "last_assistant"), advanced=True),
        Param("eval_batch_size", "Batch size khi chấm", 8, 1, 64, 1, advanced=True),
        Param("max_new_tokens", "Độ dài sinh tối đa", 512, 16, 4096, 16, "Số token model được sinh khi chấm golden.", advanced=True),
    )
    defaults = {"lr": 2e-4, "epochs": 2, "batch_size": 2, "grad_accum": 8}

    # ------------------------------------------------------------ spec

    def assemble_spec(self, body: dict) -> dict:
        ref = body.get("system")
        if not ref:
            return {"system": None}
        p = resolve_ref("system", ref)
        return {"system": {"name": p["name"], "version": p["version"], "selected_by": p["selected_by"],
                           "text": p["content"]["text"]}}

    def spec_title(self, spec: dict) -> dict[str, str]:
        system = spec.get("system")
        return {"System": ref_title(system)} if system else {}

    # ------------------------------------------------------------ dữ liệu

    def make_rows(self, spec: dict, samples: list[dict]) -> tuple[list[dict], int]:
        system = spec.get("system")
        rows = []
        for s in samples:
            messages = list(s["messages"])
            if system and messages[0]["role"] != "system":
                messages.insert(0, {"role": "system", "content": system["text"]})
            row = {"messages": messages}
            if "dataset" in s:
                row["dataset"] = s["dataset"]
            rows.append(row)
        return rows, 0

    def build_config(self, spec: dict, rows: list[dict]) -> dict:
        if not rows:
            raise ValueError("Không còn dòng hội thoại nào để train.")
        return spec

    def group_key(self, sample: dict) -> str:
        users = [m["content"] for m in sample["messages"] if m["role"] == "user"]
        return norm_text(" ".join(users))

    def sample_text(self, row: dict) -> str:
        return "\n".join(m["content"] for m in row["messages"])

    def build_stats(self, spec: dict, train: list[dict], val: list[dict]) -> dict:
        rows = train + val
        if not rows:
            return {"avg_turns": 0.0, "with_system": 0}
        turns = [sum(1 for m in r["messages"] if m["role"] == "assistant") for r in rows]
        with_system = sum(1 for r in rows if r["messages"][0]["role"] == "system")
        return {"avg_turns": round(sum(turns) / len(rows), 1), "with_system": with_system}

    # ------------------------------------------------------------ model

    def base_models(self, models: list[dict]) -> list[dict]:
        return [m for m in models
                if m["runtime"] == "vllm" and m.get("status") == "ready" and mode_of(m) == "chat"
                and m.get("has_safetensors") is not False and not m.get("file") and not m.get("lora_base")]

    def model_entry(self, job: dict) -> dict:
        base = REG.get(job["base_model"])
        if not base:
            raise ValueError("Model gốc của job này không còn trong danh sách model, không chạy thử adapter được.")
        return {"runtime": "vllm", "mode": "chat", "lora_base": base["path"], "lora_rank": job["params"]["lora_r"]}
