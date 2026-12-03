"""chat_data: dựng labels theo lượt assistant, tách đáp án, ROUGE-L / exact. Không cần torch."""

from __future__ import annotations

import re

import pytest
from finetune_runtime import chat_data
from finetune_runtime.cli import main

SPECIALS = {"<|im_start|>": 1000, "<|im_end|>": 1001}
_PIECE = re.compile("|".join(re.escape(k) for k in SPECIALS) + "|.", re.DOTALL)


class FakeTokenizer:
    """Tokenizer giả: token đặc biệt ChatML là một token, còn lại mỗi ký tự một token (id = mã ký tự)."""

    eos_token_id = 1001
    all_special_ids = list(SPECIALS.values())

    def __init__(self, qwen3: bool = False) -> None:
        self.qwen3 = qwen3  # giả lập Qwen3: bỏ <think> của lượt assistant cũ, lượt cuối có think rỗng

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        assert tokenize is False
        last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
        text = ""
        for i, m in enumerate(messages):
            content = m["content"]
            if self.qwen3 and m["role"] == "assistant":
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
                if i > last_user:
                    content = "<think>\n\n</think>\n\n" + content
            text += f"<|im_start|>{m['role']}\n{content}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return text

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        pieces = list(_PIECE.finditer(text))
        out = {"input_ids": [SPECIALS.get(m.group(), ord(m.group()[0])) for m in pieces]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(m.start(), m.end()) for m in pieces]
        return out


def decode(ids: list[int]) -> str:
    names = {v: k for k, v in SPECIALS.items()}
    return "".join(names.get(i) or chr(i) for i in ids)


MESSAGES = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "A1"},
    {"role": "user", "content": "more"},
    {"role": "assistant", "content": "A2"},
]


def learned(ids: list[int], labels: list[int]) -> str:
    return decode([x for x, lab in zip(ids, labels) if lab != chat_data.IGNORE])


def test_all_assistant_learns_every_answer_turn() -> None:
    ids, labels = chat_data.assistant_spans(FakeTokenizer(), MESSAGES, "all_assistant")
    assert len(ids) == len(labels)
    assert learned(ids, labels) == "A1<|im_end|>A2<|im_end|>"
    assert decode(ids) == FakeTokenizer().apply_chat_template(MESSAGES)
    assert labels[: len("<|im_start|>system\nS<|im_end|>\n")] == [chat_data.IGNORE] * len("<|im_start|>system\nS<|im_end|>\n")


def test_last_assistant_learns_only_final_turn() -> None:
    ids, labels = chat_data.assistant_spans(FakeTokenizer(), MESSAGES, "last_assistant")
    assert learned(ids, labels) == "A2<|im_end|>"
    assert decode(ids) == FakeTokenizer().apply_chat_template(MESSAGES)


def test_generation_prompt_is_masked() -> None:
    ids, labels = chat_data.assistant_spans(FakeTokenizer(), MESSAGES[1:3], "all_assistant")
    assert "<|im_start|>assistant" not in learned(ids, labels)


def test_max_length_cuts_and_drops_samples_without_learned_tokens() -> None:
    tok = FakeTokenizer()
    ids, labels = chat_data.assistant_spans(tok, MESSAGES, "all_assistant", max_length=10)
    assert len(ids) == len(labels) == 10
    sample = chat_data.encode_sample(tok, MESSAGES, "all_assistant", 1000)
    assert sample is not None and sample["truncated"] is False
    long_prompt = [{"role": "user", "content": "x" * 50}, {"role": "assistant", "content": "ok"}]
    assert chat_data.encode_sample(tok, long_prompt, "all_assistant", 20) is None
    cut = chat_data.encode_sample(tok, MESSAGES, "all_assistant", 33)
    assert cut is not None and cut["truncated"] is True and len(cut["input_ids"]) == 33


def test_qwen3_style_template_dropping_old_think_still_works() -> None:
    tok = FakeTokenizer(qwen3=True)
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "<think>nghi</think>A1"},
        {"role": "user", "content": "A2"},
        {"role": "assistant", "content": "A2"},
    ]
    ids, labels = chat_data.assistant_spans(tok, messages, "all_assistant")
    assert learned(ids, labels) == "A1<|im_end|>A2<|im_end|>"
    ids, labels = chat_data.assistant_spans(tok, messages, "last_assistant")
    assert learned(ids, labels) == "A2<|im_end|>"
    assert "nghi" not in decode(ids)  # template đã bỏ phần think của lượt cũ


def test_short_answer_not_matched_inside_user_text() -> None:
    messages = [{"role": "user", "content": "ok chưa"}, {"role": "assistant", "content": "ok"}]
    ids, labels = chat_data.assistant_spans(FakeTokenizer(), messages, "all_assistant")
    assert learned(ids, labels) == "ok<|im_end|>"


def test_content_missing_from_render_raises_clear_error() -> None:
    class Rewriting(FakeTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return super().apply_chat_template([{**m, "content": "?"} for m in messages], **kwargs)

    with pytest.raises(ValueError, match="Không tìm thấy"):
        chat_data.assistant_spans(Rewriting(), MESSAGES, "all_assistant")


def test_invalid_train_on_and_no_assistant() -> None:
    with pytest.raises(ValueError):
        chat_data.assistant_spans(FakeTokenizer(), MESSAGES, "khac")
    with pytest.raises(ValueError):
        chat_data.assistant_spans(FakeTokenizer(), MESSAGES[:2], "all_assistant")


def test_split_prompt() -> None:
    prompt, reference = chat_data.split_prompt(MESSAGES)
    assert prompt == MESSAGES[:-1]
    assert reference == "A2"
    with pytest.raises(ValueError):
        chat_data.split_prompt(MESSAGES[:2])


def test_normalize_keeps_vietnamese_and_drops_punctuation() -> None:
    assert chat_data.normalize("Xin  chào, Việt Nam!") == "xin chào việt nam"
    decomposed = "Việt"  # "Việt" viết dạng tổ hợp
    assert chat_data.normalize(decomposed) == "việt"


def test_exact() -> None:
    assert chat_data.exact("Xin chào!", "xin chào")
    assert not chat_data.exact("xin chào", "xin chao")


def test_rouge_l() -> None:
    assert chat_data.rouge_l("Tôi là học sinh", "tôi là học sinh.") == 1.0
    assert chat_data.rouge_l("a b c", "x y z") == 0.0
    assert chat_data.rouge_l("", "") == 1.0
    assert chat_data.rouge_l("", "abc") == 0.0
    # LCS = "tôi học sinh" (3), pred 4 từ, ref 3 từ -> P=0.75, R=1 -> F1=6/7
    assert chat_data.rouge_l("tôi rất học sinh", "tôi học sinh") == pytest.approx(6 / 7)


def test_cli_list_includes_chat_sft(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--list"]) == 0
    ids = capsys.readouterr().out.split()
    assert "decider" in ids and "chat_sft" in ids
