"""Train 2 bước chat_sft bằng model transformers tí hon tạo từ config (không tải mạng). Cần torch, transformers, peft."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

import torch  # noqa: E402
from finetune_runtime.techniques.chat_sft import INFO_FILE, ChatSft  # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast  # noqa: E402

PARAMS = {"method": "lora", "lora_r": 4, "lora_alpha": 8, "lora_dropout": 0.0, "target_modules": "attention",
          "max_length": 64, "train_on": "all_assistant", "eval_batch_size": 2, "max_new_tokens": 4}
TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>{% endif %}")


def tiny_checkpoint(folder: Path) -> str:
    from tokenizers import Tokenizer, models, pre_tokenizers

    chars = [chr(c) for c in range(32, 127)]
    vocab = {"<pad>": 0, "<eos>": 1, **{c: i + 2 for i, c in enumerate(chars)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
    tok.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>")
    fast.chat_template = TEMPLATE
    cfg = GPT2Config(vocab_size=len(vocab), n_embd=16, n_layer=1, n_head=2, n_positions=128)
    GPT2LMHeadModel(cfg).save_pretrained(folder)
    fast.save_pretrained(folder)
    return str(folder)


def test_two_steps_train_save_and_load(tmp_path: Path) -> None:
    path = tiny_checkpoint(tmp_path / "base")
    rows = [{"messages": [{"role": "user", "content": "ab"}, {"role": "assistant", "content": "cd"}]}] * 4
    t = ChatSft()
    t.load(path, {"params": PARAMS}, trainable=True)
    train = t.expand(rows)
    assert len(train) == 4 and t.n_truncated == 0
    opt = torch.optim.AdamW(t.param_groups(1e-2, PARAMS))
    t.model.train()
    first = None
    for _ in range(2):
        loss = t.loss(train[:2], None)
        first = first if first is not None else loss.item()
        loss.backward()
        opt.step()
        opt.zero_grad()
    t.model.eval()
    m = t.evaluate(train)
    assert m["loss"] > 0 and m["ppl"] > 1
    assert t.finalize(train, PARAMS)["n_truncated"] == 0

    out = tmp_path / "adapter"
    t.save(out, path)
    info = json.loads((out / INFO_FILE).read_text("utf-8"))
    assert info["method"] == "lora" and info["base_path"] == path and info["lora"]["lora_r"] == 4
    assert (out / "adapter_config.json").exists()
    assert not (out / "model.safetensors").exists()
