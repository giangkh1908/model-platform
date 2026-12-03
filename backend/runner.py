"""Bật/tắt server model trong WSL (nhiều model cùng lúc, mỗi model một cổng trong MODEL_PORTS)."""

from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass

from .config import (
    DECIDER_VENV,
    DEFAULT_OPTIONS,
    DIFFUSERS_PY,
    IMAGE_SERVER,
    LLAMA_DIR,
    MODEL_PORTS,
    RUNTIME_BINS,
    RUNTIME_NAMES,
    SERVER_PATTERNS,
    TTS_SERVER,
    VIENEU_PY,
    VLLM_BIN,
    model_url,
)
from .core import LOG, health, http_json, popen_wsl, port_in_use, pump, q, wsl
from .monitor import MON
from .registry import REG, mode_of

OPTION_LIMITS = {  # khoá: (kiểu, min, max)
    "ctx": (int, 256, 262144),
    "gpu_util": (float, 0.3, 0.95),
    "parallel": (int, 1, 32),
}


def clean_options(runtime: str, opt: dict) -> dict:
    out = {}
    for k, v in (opt or {}).items():
        if k not in DEFAULT_OPTIONS[runtime] or v in ("", None):
            continue
        typ, lo, hi = OPTION_LIMITS[k]
        try:
            out[k] = max(lo, min(hi, typ(v)))
        except (TypeError, ValueError):
            raise ValueError(f"Giá trị không hợp lệ cho {k}: {v!r}") from None
    return out


def runtime_ready(runtime: str) -> tuple[bool, str]:
    code, _ = wsl(f"test -x {q(RUNTIME_BINS[runtime])}", 30)
    if code != 0:
        return False, f"Runtime {RUNTIME_NAMES[runtime]} chưa được cài."
    return True, ""


def runtimes_info() -> list[dict]:
    """Kiểm tra cả ba runtime trong một lần gọi WSL."""
    checks = " ; ".join(f"test -x {q(p)} && echo {k}=1 || echo {k}=0" for k, p in RUNTIME_BINS.items())
    code, out = wsl(checks, 30)
    found = dict(line.strip().split("=", 1) for line in out.splitlines() if "=" in line)
    return [{"id": k, "name": RUNTIME_NAMES[k], "path": p, "installed": found.get(k) == "1"}
            for k, p in RUNTIME_BINS.items()]


def update_model(mid: str, options: dict | None = None, mode: str | None = None) -> dict:
    m = REG.require(mid)
    if options is not None:
        m["options"] = {**DEFAULT_OPTIONS[m["runtime"]], **(m.get("options") or {}),
                        **clean_options(m["runtime"], options)}
    if mode in ("chat", "embed", "rerank") and m["runtime"] != "decider":
        m["mode"] = mode
    REG.save()
    return m


VLLM_LORA_RANKS = (8, 16, 32, 64, 128, 256)  # vLLM chỉ nhận các giá trị này cho --max-lora-rank


def lora_rank_limit(rank: int) -> int:
    """Giá trị --max-lora-rank nhỏ nhất của vLLM mà không nhỏ hơn rank của adapter."""
    for limit in VLLM_LORA_RANKS:
        if limit >= rank:
            return limit
    raise ValueError(f"vLLM không chạy được adapter LoRA rank {rank} (tối đa {VLLM_LORA_RANKS[-1]}).")


def launch_script(m: dict, opt: dict, port: int) -> str:
    path, rt = m["path"], m["runtime"]
    if rt == "decider":
        ctx = min(int(opt.get("ctx", 8192)), 32768)  # decider-ai đọc state tối đa 32768 token
        # Ảnh (thư mục vision/) không bật: chưa có giao diện gửi ảnh, mà phần ảnh tốn thêm VRAM.
        # Lưới CUDA graph mặc định (66 graph) làm đầy 12 GB và khởi động hơn 5 phút; 10 graph này khởi động ~1 phút,
        # request dài hơn bucket cuối chạy eager.
        return (f"exec env PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 DECIDER_MODEL={q(path)} DECIDER_DEVICE=cuda "
                f"DECIDER_IMAGES=0 DECIDER_MAX_STATE_TOKENS={ctx} DECIDER_GRAPH_TOKEN_BUDGET=8192 "
                f"DECIDER_T_BUCKETS=256,512,1024,2048,4096,8192 DECIDER_B_BUCKETS=1,4 "
                f"{DECIDER_VENV}/bin/uvicorn decider.serve:app --host 127.0.0.1 --port {port}")
    if rt == "vllm":
        ctx = int(opt.get("ctx", 8192))
        gu = float(opt.get("gpu_util", 0.9))
        extra = {"embed": " --runner pooling --convert embed",
                 "rerank": " --runner pooling --convert classify"}.get(mode_of(m), "")
        target = path
        served = m["id"]
        if m.get("file"):  # GGUF: vLLM cần tokenizer và config của model gốc
            target = f"{path}/{m['file']}"
            extra += f" --tokenizer {q(path + '/hf')} --hf-config-path {q(path + '/hf')}"
        if m.get("lora_base"):  # adapter LoRA: phục vụ model gốc, adapter nạp thêm dưới tên của mục này
            target = m["lora_base"]
            served = f"{m['id']}__base"
            extra += (f" --enable-lora --max-lora-rank {lora_rank_limit(int(m.get('lora_rank') or 16))}"
                      f" --lora-modules {q(m['id'] + '=' + path)}")
        return (f"exec env PYTHONUNBUFFERED=1 TRITON_DEFAULT_FP_FUSION=1 {VLLM_BIN} serve {q(target)} "
                f"--served-model-name {q(served)} --host 127.0.0.1 --port {port} "
                f"--gpu-memory-utilization {gu} --max-model-len {ctx}{extra}")
    if rt == "vieneu":
        return (f"exec env PYTHONUNBUFFERED=1 HF_HUB_CACHE={q(path + '/hf')} {VIENEU_PY} {TTS_SERVER} "
                f"--name {q(m['id'])} --port {port} --device auto")
    if rt == "diffusers":
        return (f"exec env PYTHONUNBUFFERED=1 {DIFFUSERS_PY} {IMAGE_SERVER} --model {q(path)} "
                f"--name {q(m['id'])} --host 127.0.0.1 --port {port}")
    ctx = int(opt.get("ctx", 8192))
    par = int(opt.get("parallel", 4))
    mode_flag = {"embed": "--embeddings", "rerank": "--reranking"}.get(mode_of(m), "--jinja")
    return (f"cd {LLAMA_DIR} && exec env LD_LIBRARY_PATH=. ./llama-server -m {q(path + '/' + m['file'])} "
            f"--alias {q(m['id'])} --host 127.0.0.1 --port {port} -ngl 999 -c {ctx * par} -np {par} {mode_flag}")


@dataclass
class Instance:
    mid: str
    port: int
    proc: subprocess.Popen | None
    started_at: float
    ready_at: float | None = None

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None


def port_pattern(port: int) -> str:
    """Regex cho pkill/pgrep -f: khớp `--port 8001` nhưng không khớp `--port 80010`."""
    return f"--port {port}( |$)"


def model_of_url(url: str, h: dict | None = None) -> str | None:
    """Model đang phục vụ ở url này (kể cả khi bật từ ngoài panel)."""
    try:
        data = http_json(url + "/v1/models", timeout=1)
        ids = [x.get("id") for x in data.get("data", [])]
        return next((i for i in ids if REG.get(i)), ids[0] if ids else None)
    except (OSError, ValueError):
        pass
    name = (h if h is not None else health(url) or {}).get("model")
    for m in REG.public():
        # decider-ai báo đường dẫn thư mục model ở /health
        if name and (m["repo"].endswith(name) or m["id"] == name or m["path"] == name):
            return m["id"]
    return name


def vram_note(opt: dict, runtime: str) -> str:
    gpu = MON.gpu or {}
    used, total = gpu.get("mem_used"), gpu.get("mem_total")
    note = " Đã có model khác đang chạy, các model dùng chung VRAM"
    if used is not None and total is not None:
        note += f" (còn trống khoảng {max(0.0, total - used) / 1024:.1f} GB)"
    note += "."
    if runtime == "vllm":
        note += f" vLLM giữ {opt.get('gpu_util', 0.9)} VRAM theo gpu_util: hạ gpu_util nếu không đủ chỗ."
    return note


class Server:
    def __init__(self) -> None:
        self.managed: dict[str, Instance] = {}
        self.lock = threading.Lock()

    # ------------------------------------------------------------ trạng thái

    def instances(self) -> list[dict]:
        """Mọi model đang chạy hoặc đang khởi động; model bật từ ngoài panel (managed=False) cũng hiện ra."""
        now = time.time()
        rows = []
        known_ports = set()
        for inst in list(self.managed.values()):
            known_ports.add(inst.port)
            url = model_url(inst.port)
            h = health(url)
            if h is None and not inst.alive():
                if self.managed.get(inst.mid) is inst:
                    self.managed.pop(inst.mid, None)
                continue
            if h is not None and inst.ready_at is None:
                inst.ready_at = now
                LOG.add(f"=== {inst.mid} đã sẵn sàng sau {inst.ready_at - inst.started_at:.0f} giây ===")
            m = REG.get(inst.mid)
            rows.append({
                "id": inst.mid, "port": inst.port, "url": url,
                "state": "running" if h is not None else "starting",
                "runtime": m["runtime"] if m else None, "mode": mode_of(m) if m else None,
                "managed": True, "uptime": now - inst.started_at,
                "load_seconds": (inst.ready_at - inst.started_at) if inst.ready_at else None,
            })
        for port in MODEL_PORTS:
            if port in known_ports:
                continue
            url = model_url(port)
            h = health(url)
            mid = model_of_url(url, h) if h is not None else None
            if mid is None:
                continue
            m = REG.get(mid)
            rows.append({
                "id": mid, "port": port, "url": url, "state": "running",
                "runtime": m["runtime"] if m else None, "mode": mode_of(m) if m else None,
                "managed": False, "uptime": None, "load_seconds": None,
            })
        return sorted(rows, key=lambda r: r["port"])

    def any_running(self) -> bool:
        if any(i.alive() for i in list(self.managed.values())):
            return True
        return any(health(model_url(p)) is not None for p in MODEL_PORTS)

    def target(self, mid: str | None) -> tuple[str, str]:
        """(id, url) của model đích; không chỉ định thì lấy model duy nhất đang chạy."""
        if mid is not None:
            inst = self.managed.get(mid)
            if inst is not None and health(model_url(inst.port)) is not None:
                return mid, model_url(inst.port)
        rows = [r for r in self.instances() if r["state"] == "running"]
        if mid is not None:
            row = next((r for r in rows if r["id"] == mid), None)
            if row is None:
                raise ValueError(f"Model {mid} chưa chạy.")
            return mid, row["url"]
        if not rows:
            raise ValueError("Chưa có model nào đang chạy.")
        if len(rows) > 1:
            raise ValueError("Đang chạy nhiều model, hãy chọn model cần dùng.")
        return rows[0]["id"], rows[0]["url"]

    def url_of(self, mid: str | None) -> str:
        return self.target(mid)[1]

    # ------------------------------------------------------------ bật

    def _free_port(self) -> int:
        used = {i.port for i in self.managed.values()}
        for port in MODEL_PORTS:
            if port not in used and not port_in_use(port):
                return port
        raise ValueError(f"Đã dùng hết cổng ({MODEL_PORTS.start}-{MODEL_PORTS.stop - 1}), hãy tắt bớt model.")

    def start(self, mid: str, opt: dict | None = None, mode: str | None = None) -> str:
        m = REG.require(mid)
        if m["status"] != "ready":
            raise ValueError("Model chưa sẵn sàng.")
        ok, why = runtime_ready(m["runtime"])
        if not ok:
            raise ValueError(why)
        with self.lock:
            current = next((r for r in self.instances() if r["id"] == mid), None)
            if current is not None:
                self._stop_port(mid, current["port"])
            others = [r for r in self.instances() if r["id"] != mid]
            port = self._free_port()
            update_model(mid, opt or {}, mode)
            LOG.add(f"=== Bật {mid} ({RUNTIME_NAMES[m['runtime']]}, {mode_of(m)}) cổng {port} với {m['options']} ===")
            proc = popen_wsl(launch_script(m, m["options"], port))
            inst = Instance(mid, port, proc, time.time())
            self.managed[mid] = inst
            threading.Thread(target=self._watch, args=(proc, mid), daemon=True).start()
        note = vram_note(m["options"], m["runtime"]) if others else ""
        return f"Đang bật {mid} ở cổng {port}…{note}"

    def _watch(self, proc: subprocess.Popen, mid: str) -> None:
        pump(proc.stdout, mid)
        LOG.add(f"=== Tiến trình model {mid} đã thoát (mã {proc.wait()}) ===")

    # ------------------------------------------------------------ tắt

    def stop(self, mid: str) -> str:
        """Tắt riêng model `mid` (kể cả model bật từ ngoài panel, nhận theo cổng)."""
        with self.lock:
            row = next((r for r in self.instances() if r["id"] == mid), None)
            if row is None:
                return f"Model {mid} không chạy."
            return self._stop_port(mid, row["port"])

    def _pids(self, port: int) -> list[str]:
        """Tiến trình khớp cổng cùng con trực tiếp (vLLM::EngineCore không có --port trong cmdline)."""
        script = f'for p in $(pgrep -f -- {q(port_pattern(port))}); do echo $p; pgrep -P $p; done'
        _, out = wsl(script, 15)
        return [x for x in out.split() if x.isdigit()]

    def _stop_port(self, mid: str, port: int) -> str:
        LOG.add(f"=== Tắt {mid} (cổng {port}) ===")
        url = model_url(port)
        inst = self.managed.get(mid)
        pids = self._pids(port)
        wsl(f"pkill -INT -f -- {q(port_pattern(port))}", 15)
        for _ in range(40):
            if not (inst and inst.alive()) and health(url) is None:
                break
            time.sleep(0.5)
        else:
            if pids:
                wsl(f"kill -KILL {' '.join(pids)}", 15)
            if inst and inst.alive() and inst.proc:
                inst.proc.kill()
        self.managed.pop(mid, None)
        return f"Đã tắt {mid}, VRAM đã được giải phóng."

    def stop_all(self) -> str:
        """Tắt mọi model (theo tên tiến trình, không cần biết cổng)."""
        with self.lock:
            if not self.any_running():
                self.managed.clear()
                return "Không có model nào đang chạy."
            LOG.add("=== Tắt tất cả model ===")
            pat = "|".join(SERVER_PATTERNS)
            wsl(f"pkill -INT -f {q(pat)}", 15)
            for _ in range(40):
                if not self.any_running():
                    break
                time.sleep(0.5)
            else:
                wsl(f"pkill -KILL -f {q(pat)}", 15)
                for inst in self.managed.values():
                    if inst.alive() and inst.proc:
                        inst.proc.kill()
            self.managed.clear()
            return "Đã tắt mọi model, VRAM đã được giải phóng."


SERVER = Server()
