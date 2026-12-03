"""Định dạng dữ liệu: file của người dùng trông thế nào. Mỗi định dạng đổi một dòng thô thành một *dạng mẫu chuẩn*
(`sample_kind`); loại fine-tune khai báo nó nhận dạng mẫu nào và những định dạng nào (FinetuneTask.formats).

Dạng mẫu chuẩn:
  chat        {"messages": [{"role": "system" | "user" | "assistant", "content": str}, ...]}, kết thúc bằng assistant
  label       riêng của decider (decider.py)
  (sau này)   preference {"messages", "chosen", "rejected"}, text {"text"}

Thêm định dạng mới: một lớp con của DataFormat, rồi thêm vào danh sách formats của loại fine-tune dùng nó.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Field:
    """Một cột dữ liệu định dạng này cần; người dùng chọn cột nào trong file ứng với nó."""

    key: str
    label: str
    hint: str = ""
    required: bool = True


class DataFormat(ABC):
    id: str
    name: str
    description: str
    sample_kind: str
    fields: tuple[Field, ...] = ()  # () = cấu trúc cố định (vd. khoá "messages"), không cần chọn cột
    example_rows: tuple[dict, ...] = ()  # vài dòng mẫu để người dùng xem định dạng cần chuẩn bị

    @abstractmethod
    def to_sample(self, row: dict, mapping: dict[str, str]) -> dict:
        """Dòng thô của file -> mẫu chuẩn. Dòng không hợp lệ thì ném ValueError (lý do ngắn, tiếng Việt)."""

    def public(self) -> dict:
        return {"id": self.id, "name": self.name, "description": self.description, "sample_kind": self.sample_kind,
                "fields": [asdict(f) for f in self.fields], "example_rows": list(self.example_rows)}


# ---------------------------------------------------------------- dạng chat

ROLE_ALIASES = {
    "system": "system",
    "user": "user", "human": "user",
    "assistant": "assistant", "gpt": "assistant", "bot": "assistant", "model": "assistant",
}


def _text(value) -> str:
    return str(value if value is not None else "").strip()


def check_messages(messages) -> list[dict]:
    """Kiểm tra và chuẩn hoá hội thoại: system (tuỳ chọn) ở đầu, sau đó user / assistant xen kẽ bắt đầu bằng user,
    kết thúc bằng assistant (lượt model phải học). Trả về danh sách mới chỉ gồm role và content."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("hội thoại phải là danh sách tin nhắn, không được rỗng")
    out = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"tin nhắn thứ {i + 1} phải là object {{role, content}}")
        role = ROLE_ALIASES.get(_text(msg.get("role")).lower())
        content = _text(msg.get("content"))
        if role is None:
            raise ValueError(f"tin nhắn thứ {i + 1} có role lạ: {msg.get('role')!r}")
        if not content:
            raise ValueError(f"tin nhắn thứ {i + 1} rỗng")
        out.append({"role": role, "content": content})
    turns = out[1:] if out[0]["role"] == "system" else out
    if not turns:
        raise ValueError("chỉ có system, thiếu lượt user và assistant")
    for i, msg in enumerate(turns):
        expected = "user" if i % 2 == 0 else "assistant"
        if msg["role"] != expected:
            raise ValueError("user và assistant phải xen kẽ, bắt đầu bằng user (system chỉ được ở đầu)")
    if turns[-1]["role"] != "assistant":
        raise ValueError("hội thoại phải kết thúc bằng câu trả lời của assistant")
    return out


def _maybe_json(value):
    """Cột chứa JSON dạng chuỗi (vd. file CSV) -> giá trị Python."""
    if isinstance(value, str) and value.strip()[:1] in ("[", "{"):
        try:
            return json.loads(value)
        except ValueError:
            raise ValueError("cột hội thoại không phải JSON hợp lệ") from None
    return value


def _with_system(system: str, turns: list[dict]) -> list[dict]:
    return ([{"role": "system", "content": system}] if system else []) + turns


class MessagesFormat(DataFormat):
    id = "messages"
    name = "OpenAI messages"
    description = "Mỗi dòng có khoá \"messages\": danh sách {role, content}, role là system / user / assistant."
    sample_kind = "chat"
    example_rows = (
        {"messages": [{"role": "system", "content": "Bạn là trợ lý chăm sóc khách hàng."},
                      {"role": "user", "content": "Đơn của tôi giao chưa?"},
                      {"role": "assistant", "content": "Anh/chị cho em xin mã đơn để kiểm tra nhé."}]},
    )

    def to_sample(self, row: dict, mapping: dict[str, str]) -> dict:
        if "messages" not in row:
            raise ValueError("thiếu khoá \"messages\"")
        return {"messages": check_messages(_maybe_json(row["messages"]))}


class ShareGptFormat(DataFormat):
    id = "sharegpt"
    name = "ShareGPT"
    description = "Mỗi dòng có khoá \"conversations\": danh sách {from, value}, from là system / human / gpt."
    sample_kind = "chat"
    example_rows = (
        {"conversations": [{"from": "human", "value": "Thủ đô của Pháp là gì?"},
                           {"from": "gpt", "value": "Thủ đô của Pháp là Paris."}]},
    )

    def to_sample(self, row: dict, mapping: dict[str, str]) -> dict:
        conv = _maybe_json(row.get("conversations"))
        if conv is None:
            raise ValueError("thiếu khoá \"conversations\"")
        if not isinstance(conv, list):
            raise ValueError("\"conversations\" phải là danh sách")
        messages = [{"role": m.get("from"), "content": m.get("value")} if isinstance(m, dict) else m for m in conv]
        return {"messages": check_messages(messages)}


class AlpacaFormat(DataFormat):
    id = "alpaca"
    name = "Alpaca"
    description = ("Mỗi dòng có \"instruction\" (yêu cầu), \"input\" (ngữ cảnh, có thể trống), \"output\" (câu trả lời mẫu); "
                   "tuỳ chọn \"system\". Thành một lượt hỏi đáp.")
    sample_kind = "chat"
    example_rows = (
        {"instruction": "Dịch sang tiếng Anh", "input": "Xin chào", "output": "Hello"},
        {"instruction": "Tóm tắt trong một câu", "input": "Hôm nay trời mưa to nên trận đấu bị hoãn.",
         "output": "Trận đấu bị hoãn vì mưa to."},
    )

    def to_sample(self, row: dict, mapping: dict[str, str]) -> dict:
        instruction, extra, output = _text(row.get("instruction")), _text(row.get("input")), _text(row.get("output"))
        if not instruction:
            raise ValueError("thiếu \"instruction\"")
        if not output:
            raise ValueError("thiếu \"output\"")
        user = f"{instruction}\n\n{extra}" if extra else instruction
        turns = [{"role": "user", "content": user}, {"role": "assistant", "content": output}]
        return {"messages": check_messages(_with_system(_text(row.get("system")), turns))}


class PairColumnsFormat(DataFormat):
    id = "pair"
    name = "Cặp cột hỏi / đáp"
    description = "Bảng (CSV, JSON…) có một cột câu hỏi và một cột câu trả lời; chọn cột ở dưới. Thành một lượt hỏi đáp."
    sample_kind = "chat"
    fields = (
        Field("prompt", "Câu hỏi", "Câu người dùng gửi."),
        Field("response", "Câu trả lời", "Câu trả lời mẫu model phải học."),
        Field("system", "System prompt", "Riêng cho từng dòng; ô trống thì dùng system của build (nếu có).", required=False),
    )
    example_rows = (
        {"question": "Shop mở cửa mấy giờ?", "answer": "Shop mở cửa từ 8h đến 22h hằng ngày ạ."},
    )

    def to_sample(self, row: dict, mapping: dict[str, str]) -> dict:
        prompt = _text(row.get(mapping["prompt"]))
        response = _text(row.get(mapping["response"]))
        if not prompt:
            raise ValueError("thiếu câu hỏi")
        if not response:
            raise ValueError("thiếu câu trả lời")
        system = _text(row.get(mapping["system"])) if mapping.get("system") else ""
        turns = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
        return {"messages": check_messages(_with_system(system, turns))}


CHAT_FORMATS: tuple[DataFormat, ...] = (MessagesFormat(), ShareGptFormat(), AlpacaFormat(), PairColumnsFormat())
