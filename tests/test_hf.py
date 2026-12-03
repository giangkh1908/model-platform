"""inspect tìm bản tương ứng (safetensors <-> GGUF) mà không gọi mạng thật."""

import urllib.error

import pytest

from backend import hf


def api_info(repo, files, card=None, tags=()):
    return {"id": repo, "siblings": [{"rfilename": f, "size": 1_000_000_000} for f in files],
            "cardData": card or {}, "tags": list(tags), "pipeline_tag": "text-generation"}


def runtimes(res):
    return [(r["id"], r.get("repo")) for r in res["runtimes"]]


@pytest.fixture
def fake_hub(monkeypatch):
    repos = {
        "org/m": api_info("org/m", ["model.safetensors", "config.json"]),
        "org/m-GGUF": api_info("org/m-GGUF", ["m-Q4_K_M.gguf"], {"base_model": "org/m"}, ["gguf"]),
        "org/lora": api_info("org/lora", ["adapter_model.safetensors", "adapter_config.json"]),
    }
    monkeypatch.setattr(hf, "hf_api", lambda repo: repos[repo])
    listing = [
        {"id": "a/m-GGUF", "downloads": 50, "tags": ["gguf"]},
        {"id": "a/m-FP8", "downloads": 40, "tags": []},
        *({"id": f"b/m-GGUF{i}", "downloads": 10 - i, "tags": ["gguf"]} for i in range(4)),
    ]
    monkeypatch.setattr(hf, "_hf_get", lambda url, timeout=20: listing)
    return repos


def test_safetensors_offers_top_three_gguf(fake_hub):
    res = hf.inspect("org/m")
    assert runtimes(res) == [("vllm", "org/m"), ("llamacpp", "a/m-GGUF"), ("llamacpp", "b/m-GGUF0"), ("llamacpp", "b/m-GGUF1")]
    assert "a/m-GGUF" in res["runtimes"][1]["label"]


def test_gguf_offers_base_safetensors(fake_hub):
    res = hf.inspect("org/m-GGUF")
    assert runtimes(res) == [("llamacpp", "org/m-GGUF"), ("vllm", "org/m")]


def test_gguf_base_adapter_is_not_offered(fake_hub):
    fake_hub["org/m-GGUF"]["cardData"]["base_model"] = "org/lora"
    assert runtimes(hf.inspect("org/m-GGUF")) == [("llamacpp", "org/m-GGUF")]


def test_network_error_keeps_original_runtime(fake_hub, monkeypatch):
    def boom(*args, **kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(hf, "_hf_get", boom)
    res = hf.inspect("org/m")  # hf_api đã giả riêng nên inspect chính vẫn chạy
    assert runtimes(res) == [("vllm", "org/m")]
    assert "llama.cpp" in res["runtimes"][0]["note"]


def test_no_counterpart_for_other_modes(fake_hub):
    assert hf.counterparts("org/m", {}, "vllm", "decide") == []


def test_image_and_speech_repos_are_rejected(fake_hub):
    fake_hub["org/img"] = api_info("org/img", ["model_index.json", "unet/x.safetensors"])
    fake_hub["org/voice"] = {**api_info("org/voice", ["m.gguf", "config.json"]), "pipeline_tag": "text-to-speech"}
    for repo in ("org/img", "org/voice"):
        with pytest.raises(ValueError, match="sinh ảnh / giọng nói"):
            hf.inspect(repo)
