"""Interface của một loại fine-tune. Phần chung (dataset, prompt, build, hàng đợi job, chỉ số, eval) chỉ gọi
qua lớp này; thêm loại mới = viết một lớp con + một kỹ thuật ở runtime/finetune + một mục trong frontend.

Dòng dữ liệu (dataset) -> mẫu chuẩn qua một trong các định dạng (`formats`, xem formats.py). Lúc build: `assemble_spec`
gom các prompt đã chọn (đủ nội dung + phiên bản) thành `spec`; `make_rows` biến mẫu thành dòng "như thật" (đầu vào +
nhãn theo spec) gửi runtime. Ghép spec + dòng thành prompt của model là việc của runtime (docs/runtime-protocol.md)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass

from .formats import DataFormat, Field

__all__ = ["COMMON_CHARTS", "COMMON_PARAMS", "Chart", "DataFormat", "Field", "FinetuneTask", "Param", "Series"]


@dataclass(frozen=True)
class Param:
    """Một tham số train. Giao diện tự vẽ ô nhập từ danh sách này."""

    key: str
    label: str
    default: float | int | bool | str
    min: float = 0
    max: float = 0
    step: float = 1
    hint: str = ""
    kind: str = "number"  # number | bool | select
    advanced: bool = False
    choices: tuple[str, ...] = ()  # kind="select": các giá trị được chọn, default là một trong số này


@dataclass(frozen=True)
class Series:
    source: str  # "train" | "eval": loại dòng trong metrics.jsonl
    key: str
    label: str


@dataclass(frozen=True)
class Chart:
    id: str
    title: str
    series: tuple[Series, ...]
    unit: str = ""  # "%" thì nhân 100 khi hiển thị
    hint: str = ""


COMMON_PARAMS = (
    Param("lr", "Learning rate", 1e-4, 1e-6, 1e-2, 1e-5, "LoRA thường 5e-5 đến 3e-4."),
    Param("epochs", "Số epoch", 2, 1, 20),
    Param("batch_size", "Batch size", 4, 1, 64, 1, "Số mẫu mỗi lần chạy qua GPU.", advanced=True),
    Param("grad_accum", "Gradient accumulation", 4, 1, 128, 1, "Batch hiệu dụng = batch size × số này.", advanced=True),
    Param("eval_every", "Chấm val mỗi (bước)", 0, 0, 100000, 1, "0 = mỗi epoch một lần.", advanced=True),
    Param("warmup_ratio", "Warmup", 0.03, 0, 0.5, 0.01, "Tỉ lệ số bước tăng dần learning rate.", advanced=True),
    Param("weight_decay", "Weight decay", 0.0, 0, 1, 0.01, advanced=True),
    Param("max_grad_norm", "Cắt gradient", 1.0, 0.1, 100, 0.1, advanced=True),
    Param("log_every", "Ghi chỉ số mỗi (bước)", 5, 1, 1000, 1, advanced=True),
    Param("seed", "Seed", 0, 0, 1_000_000, 1, "Cùng seed, cùng dữ liệu thì chạy lại ra cùng kết quả.", advanced=True),
    Param("gradient_checkpointing", "Gradient checkpointing", True, kind="bool",
          hint="Tiết kiệm VRAM, chậm hơn khoảng 30%.", advanced=True),
)

# Platform chỉ vẽ loss / eval loss; mọi chỉ số khác (learning rate, grad norm, VRAM, accuracy…) xem trên MLflow.
COMMON_CHARTS = (
    Chart("loss", "Loss", (Series("train", "loss", "Train loss"), Series("eval", "loss", "Eval loss")),
          hint="Eval loss tăng trong khi train loss vẫn giảm: đang overfit."),
)


class FinetuneTask(ABC):
    id: str
    name: str
    description: str
    runtime_python: str  # python trong WSL chạy runtime/finetune/run.py cho loại này
    sample_kind: str  # dạng mẫu chuẩn loại này nhận (formats.py), vd. "chat"
    formats: tuple[DataFormat, ...]  # định dạng file nhận được; cái đầu tiên là mặc định
    spec_ref_keys: tuple[str, ...] = ()  # khoá trong body tạo build mà assemble_spec đọc (lưu lại để "tạo phiên bản mới")
    params: tuple[Param, ...] = ()  # tham số riêng, thêm vào COMMON_PARAMS
    defaults: dict = {}  # ghi đè giá trị mặc định của tham số chung (lớp con gán dict mới, không sửa tại chỗ)
    charts: tuple[Chart, ...] = ()

    @abstractmethod
    def assemble_spec(self, body: dict) -> dict:
        """Body tạo build (các khoá trong spec_ref_keys, vd. prompt đã chọn) -> spec đủ nội dung + phiên bản. Sai thì ValueError."""

    @abstractmethod
    def spec_title(self, spec: dict) -> dict[str, str]:
        """Tham chiếu phiên bản để hiện và gắn tag MLflow: {nhãn: "<tên>@v<N>, …"}."""

    @abstractmethod
    def sample_text(self, row: dict) -> str:
        """Phần chữ của một dòng build, để thống kê độ dài."""

    def build_stats(self, spec: dict, train: list[dict], val: list[dict]) -> dict:
        """Thống kê riêng của loại gộp vào stats của build (vd. decider: số câu dính từng gate)."""
        return {}

    @abstractmethod
    def group_key(self, sample: dict) -> str:
        """Khoá so trùng: golden có câu cùng khoá với train thì cảnh báo (điểm trên câu đó bị thổi phồng)."""

    def strata_key(self, sample: dict) -> str | None:
        """Nhóm để thống kê phân bố train/val (vd. nhãn). None = không thống kê."""
        return None

    @abstractmethod
    def base_models(self, models: list[dict]) -> list[dict]:
        """Những model trong danh sách train tiếp được bằng loại này."""

    @abstractmethod
    def make_rows(self, spec: dict, samples: list[dict]) -> tuple[list[dict], int]:
        """Mẫu của dataset -> dòng gửi runtime, nhãn theo đúng spec. Nhãn lạ thì ValueError.
        Trả về (dòng, số mẫu bị bỏ vì không còn nhãn nào trong spec)."""

    @abstractmethod
    def build_config(self, spec: dict, rows: list[dict]) -> dict:
        """Cấu hình gửi runtime (task_config), thường chính là spec. Sai (vd. quá ít intent) thì ValueError."""

    def check_eval(self, samples: list[dict], config: dict, model_name: str) -> None:  # noqa: B027 — tuỳ chọn, mặc định không kiểm tra gì
        """Tập chấm có dùng được với model train bằng `config` không (vd. nhãn lạ). Sai thì ValueError."""

    @abstractmethod
    def model_entry(self, job: dict) -> dict:
        """Mục thêm vào danh sách Model để chạy thử checkpoint (runtime, mode…)."""

    # ------------------------------------------------------------ dùng chung

    def format_of(self, format_id: str | None) -> DataFormat:
        """Định dạng theo id; None (dataset cũ chưa ghi định dạng) = định dạng đầu tiên."""
        if not format_id:
            return self.formats[0]
        for f in self.formats:
            if f.id == format_id:
                return f
        raise ValueError(f"{self.name} không nhận định dạng dữ liệu \"{format_id}\".")

    def all_params(self) -> list[Param]:
        own = {p.key for p in self.params}
        return [p for p in COMMON_PARAMS if p.key not in own] + list(self.params)

    def clean_params(self, raw: dict) -> dict:
        out = {}
        for p in self.all_params():
            value = raw.get(p.key, self.defaults.get(p.key, p.default))
            if p.kind == "bool":
                out[p.key] = bool(value)
                continue
            if p.kind == "select":
                if value not in p.choices:
                    raise ValueError(f"{p.label} phải là một trong: {', '.join(p.choices)}.")
                out[p.key] = value
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{p.label}: giá trị không hợp lệ ({value!r}).") from None
            if not p.min <= number <= p.max:
                raise ValueError(f"{p.label} phải trong khoảng {p.min} – {p.max}.")
            out[p.key] = int(number) if isinstance(p.default, int) and not isinstance(p.default, bool) else number
        return out

    def public(self, models: list[dict]) -> dict:
        params = []
        for p in self.all_params():
            d = asdict(p)
            d["default"] = self.defaults.get(p.key, p.default)
            params.append(d)
        return {
            "id": self.id, "name": self.name, "description": self.description,
            "sample_kind": self.sample_kind,
            "formats": [f.public() for f in self.formats],
            "params": params,
            "charts": [asdict(c) for c in (*COMMON_CHARTS, *self.charts)],
            "base_models": [m["id"] for m in self.base_models(models)],
        }
