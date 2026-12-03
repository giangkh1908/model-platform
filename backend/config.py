"""Cấu hình chung: đường dẫn, cổng, runtime."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
# Nạp ngay khi import config (module được import đầu tiên), trước khi hf_token đọc biến.
# Biến đã đặt sẵn trong Windows được ưu tiên hơn .env.
load_dotenv(ENV_FILE, override=False)
# Test và CI trỏ sang thư mục tạm để không đụng dữ liệu thật.
DATA = Path(os.environ.get("MODEL_PLATFORM_DATA") or ROOT / "data")
# Model registry (MLflow server, xem docker-compose.yml). Để trống thì tắt phần xuất bản model.
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
REGISTRY_FILE = DATA / "models.json"
SETTINGS_FILE = DATA / "settings.json"
FRONTEND_DIST = ROOT / "frontend" / "dist"

PANEL_HOST, PANEL_PORT = "127.0.0.1", 8100
DEV_ORIGINS = ["http://127.0.0.1:5173", "http://localhost:5173"]
MODEL_PORT = 8000  # cổng đầu tiên trong dải
MODEL_PORTS = range(MODEL_PORT, MODEL_PORT + 10)  # mỗi model đang chạy chiếm một cổng
MODEL_URL = f"http://127.0.0.1:{MODEL_PORT}"


def model_url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


GPU_VRAM_GB = 12.0

DISTRO = "Ubuntu"
HOME = "/home/giang"
MODELS_DIR = f"{HOME}/model-platform/models"
# Runtime decider-ai (Mapika/decider-*): venv này cũng cung cấp CLI hf để tải model và python cho fine-tune decider.
DECIDER_VENV = f"{HOME}/model-platform/runtimes/decider/.venv"
DECIDER_PY = f"{DECIDER_VENV}/bin/python"
# Fine-tune chat dùng chung venv decider: đã có torch, transformers, peft, accelerate. QLoRA cần thêm bitsandbytes.
CHAT_PY = DECIDER_PY
HF = f"{DECIDER_VENV}/bin/hf"
VLLM_BIN = f"{HOME}/model-platform/runtimes/vllm/.venv/bin/vllm"
LLAMA_DIR = f"{HOME}/model-platform/runtimes/llama.cpp/current/llama-b12600"


def wsl_path(path: Path) -> str:
    """Đường dẫn Windows (ổ C:) nhìn từ trong WSL (/mnt/c/...)."""
    posix = path.resolve().as_posix()
    if ":" not in posix:  # đang chạy trên Linux (vd. máy CI): đường dẫn đã đúng dạng Linux
        return posix
    drive, rest = posix.split(":", 1)
    return f"/mnt/{drive.lower()}{rest}"


FINETUNE_DIR = DATA / "finetune"  # job, dữ liệu đã chia, chỉ số (phía Windows, backend đọc trực tiếp)
# Runtime fine-tune nằm trong repo này (runtime/finetune), chạy trong WSL qua python của venv từng kỹ thuật.
FINETUNE_RUN = wsl_path(ROOT / "runtime" / "finetune" / "run.py")
FINETUNE_OUT = f"{HOME}/model-platform/finetune"  # checkpoint sau fine-tune (phía WSL, đọc ghi nhanh hơn /mnt/c)
SERVER_PATTERNS = ["decider.serve:app", "vllm serve", "llama-server", "VLLM::EngineCore"]

RUNTIME_NAMES = {"decider": "Decider (decider-ai)", "vllm": "vLLM", "llamacpp": "llama.cpp"}
RUNTIME_BINS = {"decider": f"{DECIDER_VENV}/bin/uvicorn", "vllm": VLLM_BIN, "llamacpp": f"{LLAMA_DIR}/llama-server"}
DEFAULT_OPTIONS = {
    "decider": {"ctx": 8192},
    "vllm": {"ctx": 8192, "gpu_util": 0.9},
    "llamacpp": {"ctx": 8192, "parallel": 4},
}
MODES = [
    {"id": "chat", "name": "Chat (sinh chữ)"},
    {"id": "embed", "name": "Embedding (vector)"},
    {"id": "rerank", "name": "Reranker (xếp hạng tài liệu)"},
]

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ROOT_PID_ENV = "MODEL_PLATFORM_ROOT_PID"  # PID của tiến trình chạy platform_server.py (tiến trình giám sát khi --reload)
