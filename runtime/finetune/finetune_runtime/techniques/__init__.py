"""Các kỹ thuật fine-tune đã đăng ký. Thêm kỹ thuật mới: viết techniques/<id>.py (lớp con của Technique) rồi thêm một dòng vào TECHNIQUES.
Import ở đây không được kéo theo torch (run.py --list và test chạy trên máy không có GPU)."""

from __future__ import annotations

from ..technique import Technique
from .chat_sft import ChatSft
from .decider import DeciderTechnique

TECHNIQUES: dict[str, type[Technique]] = {t.id: t for t in (DeciderTechnique, ChatSft)}
