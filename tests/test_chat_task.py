"""Loại fine-tune chat_sft: spec, dòng build, tham số, model gốc và lệnh chạy adapter (không cần WSL / GPU)."""

import pytest

from backend.finetune import chat
from backend.finetune.chat import ChatSftTask
from backend.runner import launch_script, lora_rank_limit

TASK = ChatSftTask()
SYSTEM = {"name": "cskh", "version": 3, "selected_by": "prod", "text": "Bạn là trợ lý."}


def sample(*roles_texts, dataset="d1"):
    return {"messages": [{"role": r, "content": t} for r, t in roles_texts], "dataset": dataset}


def test_assemble_spec_without_system():
    assert TASK.assemble_spec({}) == {"system": None}
    assert TASK.assemble_spec({"system": None}) == {"system": None}
    assert TASK.spec_title({"system": None}) == {}


def test_assemble_spec_with_system(monkeypatch):
    calls = []

    def fake_resolve(kind, ref):
        calls.append((kind, ref))
        return {"name": "cskh", "version": 3, "selected_by": "prod", "content": {"text": "Bạn là trợ lý."}}

    monkeypatch.setattr(chat, "resolve_ref", fake_resolve)
    spec = TASK.assemble_spec({"system": {"id": "cskh", "label": "prod"}})
    assert spec == {"system": SYSTEM}
    assert calls == [("system", {"id": "cskh", "label": "prod"})]
    assert TASK.spec_title(spec) == {"System": "cskh@v3"}


def test_make_rows_inserts_system_only_when_missing():
    plain = sample(("user", "Chào"), ("assistant", "Xin chào"))
    own = sample(("system", "Riêng"), ("user", "Hi"), ("assistant", "Hello"), dataset="d2")
    rows, dropped = TASK.make_rows({"system": SYSTEM}, [plain, own])
    assert dropped == 0
    assert rows[0]["messages"][0] == {"role": "system", "content": "Bạn là trợ lý."}
    assert rows[0]["dataset"] == "d1"
    assert rows[1]["messages"][0]["content"] == "Riêng"
    assert len(rows[1]["messages"]) == 3
    assert len(plain["messages"]) == 2  # không sửa mẫu gốc


def test_make_rows_without_system_keeps_messages():
    rows, _ = TASK.make_rows({"system": None}, [sample(("user", "a"), ("assistant", "b"))])
    assert [m["role"] for m in rows[0]["messages"]] == ["user", "assistant"]


def test_build_config_rejects_empty():
    with pytest.raises(ValueError):
        TASK.build_config({"system": None}, [])
    assert TASK.build_config({"system": None}, [{"messages": []}]) == {"system": None}


def test_keys_and_text():
    s = sample(("system", "S"), ("user", "Chào  Bạn"), ("assistant", "x"), ("user", "Hỏi nữa"), ("assistant", "y"))
    assert TASK.group_key(s) == TASK.group_key(sample(("user", "chào bạn"), ("assistant", "z"), ("user", "hỏi nữa"),
                                                      ("assistant", "w")))
    assert TASK.strata_key(s) is None
    assert TASK.sample_text(s) == "S\nChào  Bạn\nx\nHỏi nữa\ny"


def test_build_stats():
    one = sample(("system", "S"), ("user", "a"), ("assistant", "b"))
    two = sample(("user", "a"), ("assistant", "b"), ("user", "c"), ("assistant", "d"))
    assert TASK.build_stats({}, [one], [two]) == {"avg_turns": 1.5, "with_system": 1}
    assert TASK.build_stats({}, [], []) == {"avg_turns": 0.0, "with_system": 0}


def test_clean_params_select():
    params = TASK.clean_params({})
    assert params["method"] == "lora"
    assert params["train_on"] == "all_assistant"
    assert params["lr"] == 2e-4
    assert params["lora_r"] == 16
    assert TASK.clean_params({"method": "lora", "target_modules": "attention"})["method"] == "lora"
    with pytest.raises(ValueError, match="qlora"):
        TASK.clean_params({"method": "full"})
    with pytest.raises(ValueError):
        TASK.clean_params({"lora_r": 1000})


def test_base_models_filter():
    ok = {"id": "qwen", "runtime": "vllm", "status": "ready", "mode": "chat", "has_safetensors": True}
    legacy = {"id": "old", "runtime": "vllm", "status": "ready"}  # không ghi mode / has_safetensors = chat, có safetensors
    models = [
        ok, legacy,
        {**ok, "id": "bin", "has_safetensors": False},
        {**ok, "id": "gguf", "file": "m.gguf"},
        {**ok, "id": "adapter", "lora_base": "/x"},
        {**ok, "id": "embed", "mode": "embed"},
        {**ok, "id": "dl", "status": "downloading"},
        {**ok, "id": "llama", "runtime": "llamacpp"},
        {"id": "dec", "runtime": "decider", "status": "ready"},
    ]
    assert [m["id"] for m in TASK.base_models(models)] == ["qwen", "old"]


def test_model_entry(monkeypatch):
    monkeypatch.setattr(chat.REG, "get", lambda mid: {"id": mid, "path": "/models/qwen"} if mid == "qwen" else None)
    job = {"base_model": "qwen", "params": {"lora_r": 32}}
    assert TASK.model_entry(job) == {"runtime": "vllm", "mode": "chat", "lora_base": "/models/qwen", "lora_rank": 32}
    with pytest.raises(ValueError):
        TASK.model_entry({"base_model": "mất", "params": {"lora_r": 8}})


@pytest.mark.parametrize(("rank", "limit"), [(1, 8), (8, 8), (9, 16), (16, 16), (17, 32), (64, 64), (100, 128), (256, 256)])
def test_lora_rank_limit(rank, limit):
    assert lora_rank_limit(rank) == limit


def test_launch_script_adapter():
    m = {"id": "ft-x", "runtime": "vllm", "path": "/ft/out", "lora_base": "/models/qwen", "lora_rank": 20}
    script = launch_script(m, {"ctx": 4096, "gpu_util": 0.8}, 8001)
    assert "serve /models/qwen " in script
    assert "--served-model-name ft-x__base" in script
    assert "--enable-lora --max-lora-rank 32" in script
    assert "--lora-modules ft-x=/ft/out" in script
    assert "--port 8001" in script
    assert "--gpu-memory-utilization 0.8 --max-model-len 4096" in script


def test_launch_script_plain_vllm_unchanged():
    m = {"id": "qwen", "runtime": "vllm", "path": "/models/qwen"}
    script = launch_script(m, {"ctx": 4096, "gpu_util": 0.8}, 8001)
    assert "--served-model-name qwen " in script
    assert "lora" not in script
