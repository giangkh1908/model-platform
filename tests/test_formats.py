"""Bốn định dạng dữ liệu chat: dòng hợp lệ thành mẫu chuẩn, dòng sai bị từ chối với lý do."""

import json

import pytest

from backend.finetune.formats import AlpacaFormat, MessagesFormat, PairColumnsFormat, ShareGptFormat, check_messages

TURNS = [{"role": "user", "content": "Chào"}, {"role": "assistant", "content": "Xin chào"}]


def test_messages_valid():
    row = {"messages": [{"role": "system", "content": "Bạn là bot"}, *TURNS]}
    assert MessagesFormat().to_sample(row, {}) == {"messages": row["messages"]}


def test_messages_json_string_from_csv():
    row = {"messages": json.dumps(TURNS)}
    assert MessagesFormat().to_sample(row, {}) == {"messages": TURNS}
    with pytest.raises(ValueError, match="JSON"):
        MessagesFormat().to_sample({"messages": "[không phải json"}, {})


def test_messages_missing_key():
    with pytest.raises(ValueError, match="messages"):
        MessagesFormat().to_sample({"text": "x"}, {})


def test_sharegpt_valid_and_aliases():
    row = {"conversations": [{"from": "human", "value": "Chào"}, {"from": "gpt", "value": "Xin chào"}]}
    assert ShareGptFormat().to_sample(row, {}) == {"messages": TURNS}
    as_text = {"conversations": json.dumps(row["conversations"])}
    assert ShareGptFormat().to_sample(as_text, {}) == {"messages": TURNS}


def test_alpaca_valid():
    row = {"instruction": "Dịch", "input": "Xin chào", "output": "Hello", "system": "Dịch giả"}
    sample = AlpacaFormat().to_sample(row, {})
    assert sample["messages"][0] == {"role": "system", "content": "Dịch giả"}
    assert sample["messages"][1]["content"] == "Dịch\n\nXin chào"
    assert sample["messages"][2] == {"role": "assistant", "content": "Hello"}


def test_alpaca_missing_output():
    with pytest.raises(ValueError, match="output"):
        AlpacaFormat().to_sample({"instruction": "Dịch"}, {})


def test_pair_valid_with_optional_system():
    mapping = {"prompt": "q", "response": "a"}
    assert PairColumnsFormat().to_sample({"q": "Chào", "a": "Xin chào"}, mapping) == {"messages": TURNS}
    sample = PairColumnsFormat().to_sample({"q": "Chào", "a": "Xin chào", "s": "Bot"}, {**mapping, "system": "s"})
    assert sample["messages"][0] == {"role": "system", "content": "Bot"}


def test_pair_empty_cells():
    mapping = {"prompt": "q", "response": "a"}
    with pytest.raises(ValueError, match="câu trả lời"):
        PairColumnsFormat().to_sample({"q": "Chào", "a": " "}, mapping)


def test_unknown_role():
    with pytest.raises(ValueError, match="role lạ"):
        check_messages([{"role": "tool", "content": "x"}, *TURNS])


def test_not_alternating():
    with pytest.raises(ValueError, match="xen kẽ"):
        check_messages([TURNS[0], TURNS[0], TURNS[1]])
    with pytest.raises(ValueError, match="xen kẽ"):
        check_messages([TURNS[0], TURNS[1], {"role": "system", "content": "muộn"}, TURNS[1]])


def test_must_end_with_assistant():
    with pytest.raises(ValueError, match="kết thúc"):
        check_messages([*TURNS, {"role": "user", "content": "Còn gì nữa?"}])


def test_empty_and_only_system():
    with pytest.raises(ValueError):
        check_messages([])
    with pytest.raises(ValueError, match="chỉ có system"):
        check_messages([{"role": "system", "content": "x"}])
