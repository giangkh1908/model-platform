"""Xử lý mẫu hội thoại cho chat_sft: tách đáp án, dựng labels chỉ trên lượt assistant, chỉ số văn bản.
Thuần Python (tokenizer truyền vào), test được không cần torch."""

from __future__ import annotations

import re
import unicodedata

IGNORE = -100
TRAIN_ON = ("all_assistant", "last_assistant")
_WORD = re.compile(r"\w+", re.UNICODE)


def split_prompt(messages: list[dict]) -> tuple[list[dict], str]:
    """Bỏ câu assistant cuối làm đáp án: (các lượt trước đó, nội dung đáp án)."""
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("Mẫu hội thoại phải kết thúc bằng câu của assistant.")
    return list(messages[:-1]), messages[-1]["content"]


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _locate(text: str, message: dict, start: int, strict: bool) -> tuple[int, int] | None:
    """Vị trí ký tự của content `message` trong chuỗi đã render, tìm từ `start`. Template có thể strip khoảng trắng
    hoặc bỏ <think>…</think> của lượt cũ nên thử thêm các dạng đó."""
    content = message.get("content") or ""
    for candidate in (content, content.strip(), _THINK.sub("", content).strip()):
        at = text.find(candidate, start)
        if at >= 0:
            return at, at + len(candidate)
    if strict:
        raise ValueError(f"Không tìm thấy câu trả lời của assistant trong văn bản chat template render ra: "
                         f"\"{content[:40]}…\". Template của model có thể đã sửa nội dung lượt này.")
    return None


def _content_spans(text: str, messages: list[dict], train_on: str) -> list[tuple[int, int]]:
    """Đoạn ký tự content của các lượt assistant cần học. Tìm tuần tự từ trái sang qua mọi lượt (lượt user / system
    lỏng: không thấy thì bỏ qua) để câu assistant ngắn như "ok" không bị khớp nhầm vào lời user trước nó."""
    if train_on not in TRAIN_ON:
        raise ValueError(f"train_on \"{train_on}\" không hợp lệ (chọn: {', '.join(TRAIN_ON)}).")
    spans: list[tuple[int, int]] = []
    cursor = 0
    for m in messages:
        found = _locate(text, m, cursor, strict=m.get("role") == "assistant")
        if found is None:
            continue
        cursor = found[1]
        if m.get("role") == "assistant":
            spans.append(found)
    if not spans:
        raise ValueError("Mẫu hội thoại không có câu của assistant.")
    return spans[-1:] if train_on == "last_assistant" else spans


def _is_stop(tokenizer, token_id: int) -> bool:
    return token_id == tokenizer.eos_token_id or token_id in set(tokenizer.all_special_ids)


def _span_tokens(tokenizer, ids: list[int], offsets: list, start: int, end: int) -> list[int]:
    """Chỉ số token của một đoạn content [start, end): token chạm vào đoạn đó, cộng token kết thúc lượt ngay sau
    (vd. <|im_end|>) để model học dừng."""
    hit = [i for i, (s, e) in enumerate(offsets) if e > s and s < end and e > start]
    if hit and hit[-1] + 1 < len(ids) and _is_stop(tokenizer, ids[hit[-1] + 1]):
        hit.append(hit[-1] + 1)
    return hit


def assistant_spans(tokenizer, messages: list[dict], train_on: str,
                    max_length: int | None = None) -> tuple[list[int], list[int]]:
    """(input_ids, labels): render cả hội thoại một lần, token được học là token chạm vào content của lượt assistant
    cộng token kết thúc lượt ngay sau (vd. <|im_end|>) để model học dừng; còn lại -100. Không phụ thuộc việc template
    đổi phần trước khi thêm lượt mới. Cắt ở `max_length`; mọi label bằng -100 nghĩa là mẫu không có gì để học."""
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    offsets = list(enc["offset_mapping"])
    keep = [False] * len(ids)
    for start, end in _content_spans(text, messages, train_on):
        for i in _span_tokens(tokenizer, ids, offsets, start, end):
            keep[i] = True
    labels = [x if k else IGNORE for x, k in zip(ids, keep)]
    if max_length is not None:
        ids, labels = ids[:max_length], labels[:max_length]
    return ids, labels


def render_spans(tokenizer, messages: list[dict]) -> dict:
    """Chuỗi sau khi ghép chat template và các đoạn ký tự [start, end) được tính loss: `learned` (train_on =
    all_assistant) và `last_only` (last_assistant). Cùng logic với assistant_spans nên khớp đúng thứ train sẽ học."""
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), list(enc["offset_mapping"])

    def ranges(train_on: str) -> list[list[int]]:
        out = []
        for start, end in _content_spans(text, messages, train_on):
            hit = _span_tokens(tokenizer, ids, offsets, start, end)
            out.append([min([start] + [offsets[i][0] for i in hit]), max([end] + [offsets[i][1] for i in hit])])
        return out

    return {"text": text, "learned": ranges("all_assistant"), "last_only": ranges("last_assistant")}


def encode_sample(tokenizer, messages: list[dict], train_on: str, max_length: int) -> dict | None:
    """Mẫu train {input_ids, labels, truncated}; None nếu sau khi cắt không còn token nào được học."""
    ids, labels = assistant_spans(tokenizer, messages, train_on)
    truncated = len(ids) > max_length
    ids, labels = ids[:max_length], labels[:max_length]
    if all(x == IGNORE for x in labels):
        return None
    return {"input_ids": ids, "labels": labels, "truncated": truncated}


# ---------------------------------------------------------------- chỉ số văn bản


def normalize(text: str) -> str:
    """Chữ thường, bỏ dấu câu, gộp khoảng trắng; giữ chữ có dấu tiếng Việt (NFC)."""
    return " ".join(_WORD.findall(unicodedata.normalize("NFC", text).lower()))


def exact(pred: str, ref: str) -> bool:
    return normalize(pred) == normalize(ref)


def _lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L F1 theo LCS trên từ (0-1)."""
    p, r = normalize(pred).split(), normalize(ref).split()
    if not p or not r:
        return 1.0 if not p and not r else 0.0
    lcs = _lcs(p, r)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(p), lcs / len(r)
    return 2 * precision * recall / (precision + recall)
