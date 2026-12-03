"""Nạp model HF và gắn LoRA / QLoRA, dùng chung cho các kỹ thuật HF (chat_sft, sau này dpo, cpt...).

Import torch / transformers / peft đặt trong hàm để `run.py --list` và test chạy được trên máy không có GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

METHODS = ("qlora", "lora")
TARGET_MODULES = {
    "all_linear": "all-linear",
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
}


def load_causal_lm(path: str, method: str, trainable: bool, gradient_checkpointing: bool = False):
    """Model ngôn ngữ nhân quả từ `path`. qlora: 4-bit nf4 (double quant, tính bf16); lora: bf16.
    Chỉ qlora + trainable mới `prepare_model_for_kbit_training` (ép norm sang fp32, bật input grads)."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if method not in METHODS:
        raise ValueError(f"Cách train \"{method}\" không hợp lệ (chọn: {', '.join(METHODS)}).")
    cuda = torch.cuda.is_available()
    kwargs: dict = {"torch_dtype": torch.bfloat16 if cuda else torch.float32}
    if cuda:
        kwargs["device_map"] = {"": 0}
    if method == "qlora":
        if not cuda:
            raise ValueError("QLoRA cần GPU CUDA (bitsandbytes). Chọn cách train \"lora\" hoặc chạy trên GPU.")
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            raise ValueError("QLoRA cần thư viện bitsandbytes, venv chưa cài. Chọn cách train \"lora\" "
                             "hoặc cài bitsandbytes vào venv (README, mục Runtime fine-tune).") from None
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    if method == "qlora" and trainable:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = not trainable
    return model


def attach_lora(model, params: dict):
    """Gắn adapter LoRA theo params (lora_r, lora_alpha, lora_dropout, target_modules)."""
    from peft import LoraConfig, get_peft_model

    target = params.get("target_modules", "all_linear")
    if target not in TARGET_MODULES:
        raise ValueError(f"target_modules \"{target}\" không hợp lệ (chọn: {', '.join(TARGET_MODULES)}).")
    config = LoraConfig(r=int(params.get("lora_r", 16)), lora_alpha=int(params.get("lora_alpha", 32)),
                        lora_dropout=float(params.get("lora_dropout", 0.05)),
                        target_modules=TARGET_MODULES[target], task_type="CAUSAL_LM")
    return get_peft_model(model, config)


def read_info(adapter_dir: str | Path, info_file: str) -> dict:
    path = Path(adapter_dir) / info_file
    if not path.exists():
        raise ValueError(f"Thư mục adapter thiếu {info_file}: {adapter_dir}")
    return json.loads(path.read_text("utf-8"))


def load_adapter_for_eval(adapter_dir: str | Path, info_file: str = "chat_sft_info.json"):
    """Model gốc (đường dẫn ở adapter_config.json, nạp theo `method` trong file thông tin) + adapter, ở chế độ eval."""
    from peft import PeftModel

    adapter_dir = Path(adapter_dir)
    config_path = adapter_dir / "adapter_config.json"
    if not config_path.exists():
        raise ValueError(f"Không phải thư mục adapter PEFT (thiếu adapter_config.json): {adapter_dir}")
    base_path = json.loads(config_path.read_text("utf-8"))["base_model_name_or_path"]
    info = read_info(adapter_dir, info_file)
    base = load_causal_lm(base_path, info.get("method", "lora"), trainable=False)
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    model.eval()
    return model
