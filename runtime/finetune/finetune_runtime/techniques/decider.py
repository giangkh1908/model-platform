"""Fine-tune / chấm model ra quyết định của decider-ai (Mapika/decider-*) với một bộ quyết định
(runtime protocol v2, docs/runtime-protocol.md).

Đầu vào: task_config = spec {system, intents[{key, policy}], gates[{key, policy, question}]} và các dòng
{input, history, intent, gates: {key: bool}}. Runtime tự ghép prompt của model:

  state  = system + policy các intent + policy các gate      <- giống hệt mọi request: đặt đầu để serving cache được
           + lịch sử + câu người dùng                         <- phần riêng của mỗi request
  câu hỏi intent = choice, lựa chọn chỉ ghi tên intent (policy đã ở state; decider đọc state kỹ hơn câu hỏi)
  câu hỏi gate   = mỗi gate một noul

Câu hỏi được dựng bằng chính decider.systemone.render_question và decider.prompt.build, nên prompt lúc train giống hệt
prompt mà `uvicorn decider.serve:app` dựng cho request /v1/systemone tương đương (request_of). Mỗi câu hỏi một dòng
(independent), như serving mặc định.

Mỗi dòng thành một mẫu intent (nếu có nhãn intent) + một mẫu cho mỗi gate có nhãn. Train LoRA trên mọi lớp tuyến tính
(model 4B không train đủ tham số được trên GPU 12 GB), xáo thứ tự lựa chọn như công thức gốc để model không học thuộc
vị trí. Lưu: gộp LoRA vào trọng số, ghi decider_config.json (temperature mới) để serve đọc thẳng, kèm
finetune_meta.json (spec, temperature, ngưỡng).
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

from .. import classify_metrics as cm
from ..files import RunFiles, write_json
from ..technique import Technique

META_FILE = "finetune_meta.json"
CONFIG_FILE = "decider_config.json"
DEFAULT_INTENT_QUESTION = "Người dùng đang cần gì? Chọn đúng một intent theo các policy ở trên."
NOUL_SLOTS = ("false", "true")  # cùng thứ tự lựa chọn "no", "yes" của câu noul trong decider-ai
ROLE_NAMES = {"user": "user", "human": "user", "assistant": "AI", "ai": "AI", "bot": "AI", "system": "system"}
MAX_MISTAKES = 50
MAX_STATE_TOKENS = 32768  # giới hạn state của decider-ai serve
DEFAULT_TEMPERATURE = 1.0


# ---------------------------------------------------------------- ghép prompt (không cần torch, test được)


def format_history(history) -> str:
    """Lịch sử hội thoại -> dòng "user: …" / "AI: …". Nhận chuỗi sẵn, hoặc danh sách {role, content}."""
    if not history:
        return ""
    if isinstance(history, str):
        stripped = history.strip()
        if not stripped.startswith("["):
            return stripped
        try:
            history = json.loads(stripped)
        except ValueError:
            return stripped
    lines = []
    for turn in history:
        if isinstance(turn, dict):
            role = ROLE_NAMES.get(str(turn.get("role", "")).lower(), turn.get("role", "user"))
            lines.append(f"{role}: {turn.get('content', '')}")
        else:
            lines.append(str(turn))
    return "\n".join(lines)


def shared_state(spec: dict) -> str:
    """Phần đầu state giống nhau ở mọi request của cùng một spec (serving cache phần này)."""
    parts = [spec["system"]["text"].strip()]
    if spec.get("intents"):
        parts.append("## Intent\n" + "\n\n".join(f"### {i['key']}\n{i['policy'].strip()}" for i in spec["intents"]))
    if spec.get("gates"):
        parts.append("## Gate\n" + "\n\n".join(f"### {g['key']}\n{g['policy'].strip()}" for g in spec["gates"]))
    return "\n\n".join(parts)


def render_state_text(spec: dict, row: dict) -> str:
    text = shared_state(spec)
    history = format_history(row.get("history"))
    if history:
        text += f"\n\n## Lịch sử hội thoại\n{history}"
    return text + f"\n\n## Người dùng\n{row['input'].strip()}"


def intent_question(spec: dict) -> dict:
    return {"type": "choice", "instructions": spec["system"].get("intent_question") or DEFAULT_INTENT_QUESTION,
            "criteria": {i["key"]: None for i in spec["intents"]}}


def gate_question(gate: dict) -> dict:
    question = gate.get("question") or f"Câu của người dùng có thuộc trường hợp gate \"{gate['key']}\" ở trên không?"
    return {"type": "noul", "instructions": question}


def expand_rows(spec: dict, rows: list[dict]) -> list[dict]:
    """Mỗi dòng -> mẫu {row, q, key, gold}: q "intent" (gold = tên intent) hoặc "gate" (gold = "true"/"false")."""
    gates = {g["key"] for g in spec.get("gates", [])}
    intents = {i["key"] for i in spec.get("intents", [])}
    out = []
    for r in rows:
        if r.get("intent") and r["intent"] in intents:
            out.append({"row": r, "q": "intent", "key": "intent", "gold": r["intent"]})
        for key, value in (r.get("gates") or {}).items():
            if key in gates:
                out.append({"row": r, "q": "gate", "key": key, "gold": NOUL_SLOTS[int(bool(value))]})
    return out


def request_of(spec: dict, row: dict) -> dict:
    """Request /v1/systemone tương đương (để xem / để serving dùng): một state, intent + mọi gate."""
    questions = {}
    if spec.get("intents"):
        questions["intent"] = intent_question(spec)
    for g in spec.get("gates", []):
        questions[f"gate_{g['key']}"] = gate_question(g)
    return {"state": render_state_text(spec, row), "questions": questions}


# ---------------------------------------------------------------- task


class _NoShuffle:
    """Giữ thứ tự lựa chọn như serving (decider.infer._NoShuffle)."""

    def shuffle(self, x: list) -> None:
        pass

    def sample(self, xs: list, k: int) -> list:
        return xs[:k]


class DeciderTechnique(Technique):
    id = "decider"

    def load(self, path: str, config: dict, trainable: bool) -> None:
        import torch
        from decider.model import DecisionModel
        from decider.prompt import chat_for_model, load_decider_config

        params = config.get("params") or {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = DecisionModel(path, grad_ckpt=False).to(self.device)
        self.tok = self.model.tok
        self.decider_config: dict = load_decider_config(path)
        self.chat = chat_for_model(path, self.tok)
        self.spec: dict = config["task_config"]
        self.gates = {g["key"]: g for g in self.spec.get("gates", [])}
        self.intent_keys = [i["key"] for i in self.spec.get("intents", [])]
        self.max_length = int(params.get("max_length") or MAX_STATE_TOKENS)
        self.eval_batch = int(params.get("eval_batch_size", 4))
        self.label_smoothing = float(params.get("label_smoothing", 0.0))
        self.questions: dict[str, dict] = {}
        self.peft = None
        self.model.requires_grad_(False)
        if trainable:
            from peft import LoraConfig, get_peft_model

            lora = LoraConfig(r=int(params.get("lora_r", 16)), lora_alpha=int(params.get("lora_alpha", 32)),
                              lora_dropout=0.0, target_modules="all-linear")
            # get_peft_model chèn LoRA thẳng vào self.model.lm, nên DecisionModel vẫn gọi được lm.model / lm.lm_head.
            self.peft = get_peft_model(self.model.lm, lora)

    def expand(self, rows: list[dict]) -> list[dict]:
        return expand_rows(self.spec, rows)

    def enable_gradient_checkpointing(self) -> None:
        self.model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def param_groups(self, lr: float, params: dict) -> list[dict]:
        return [{"params": [p for p in self.model.parameters() if p.requires_grad], "lr": lr}]

    # ------------------------------------------------------------ mã hoá

    def _question(self, example: dict) -> dict:
        """Câu hỏi đã render (decider.systemone.render_question); mọi mẫu cùng khoá có cùng câu hỏi nên nhớ lại."""
        from decider.systemone import render_question

        key = example["key"]
        if key not in self.questions:
            if example["q"] == "intent":
                spec = intent_question(self.spec)
            else:
                spec = gate_question(self.gates[key])
            self.questions[key] = render_question(spec)
        return self.questions[key]

    def _slots(self, example: dict) -> list[str]:
        return list(self.intent_keys) if example["q"] == "intent" else list(NOUL_SLOTS)

    def _encode(self, example: dict, rng) -> dict:
        """-> item của decider.prompt.build (ids, slots, golds, nopts, perms); rng=None giữ thứ tự lựa chọn."""
        from decider.infer import Example, Q
        from decider.prompt import MAX_OPTIONS, build

        rq = self._question(example)
        state = render_state_text(self.spec, example["row"])
        # build cắt bớt phần cuối state cho vừa, mà câu người dùng nằm ở cuối: báo lỗi thay vì train trên câu bị cắt.
        size = len(self.tok.encode("Context:\n" + state, add_special_tokens=False))
        if size > self.max_length:
            text = example["row"]["input"][:40]
            raise ValueError(f"Câu \"{text}…\" có state dài {size} token, vượt độ dài tối đa {self.max_length}. "
                             "Tăng \"Độ dài tối đa\" hoặc rút gọn system / policy.")
        gold = self._slots(example).index(example["gold"])
        sample = Example(state, [Q(rq["question"], list(rq["options"]), gold)])
        return build(sample, self.tok, rng or _NoShuffle(), max_options=MAX_OPTIONS, max_ctx_tokens=self.max_length,
                     chat=self.chat)

    def _forward(self, items: list[dict]):
        """Logit của từng mẫu trên các nhãn lựa chọn [N, MAX_OPTIONS]; nhãn không có lựa chọn là -inf."""
        import torch
        from decider.model import collate

        batch = collate(items, self.tok.pad_token_id)
        batch = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        return self.model(batch).float(), batch

    # ------------------------------------------------------------ train

    def loss(self, rows: list[dict], rng: random.Random):
        import torch

        logits, batch = self._forward([self._encode(ex, rng) for ex in rows])
        log_probs = torch.log_softmax(logits, -1)
        nll = -log_probs.gather(1, batch["golds"][:, None]).squeeze(1)
        if self.label_smoothing <= 0:
            return nll.mean()
        # Chỉ làm mượt trên các lựa chọn có thật: F.cross_entropy rải cả lên các nhãn -inf và cho loss vô cùng.
        valid = torch.arange(logits.shape[1], device=logits.device)[None, :] < batch["nopts"][:, None]
        mean_lp = log_probs.masked_fill(~valid, 0.0).sum(1) / batch["nopts"]
        return ((1 - self.label_smoothing) * nll - self.label_smoothing * mean_lp).mean()

    def log_probs(self, examples: list[dict]) -> list[list[float]]:
        """Log-xác suất (temperature 1) theo thứ tự lựa chọn chuẩn (intent theo spec, gate false/true), không xáo."""
        import torch

        items = [self._encode(ex, None) for ex in examples]
        order = sorted(range(len(examples)), key=lambda i: len(items[i]["ids"]))  # gom câu dài gần nhau, ít padding
        out: list[list[float]] = [[] for _ in examples]
        with torch.inference_mode():
            for s in range(0, len(order), self.eval_batch):
                idx = order[s:s + self.eval_batch]
                logits, _ = self._forward([items[i] for i in idx])
                for i, lp in zip(idx, torch.log_softmax(logits, -1).cpu().tolist()):
                    perm = items[i]["perms"][0]
                    canonical = [0.0] * len(perm)
                    for j, option in enumerate(perm):
                        canonical[option] = lp[j]
                    out[i] = canonical
        return out

    def _gold(self, examples: list[dict]) -> list[int]:
        return [self._slots(ex).index(ex["gold"]) for ex in examples]

    def _split(self, examples: list[dict]) -> tuple[list[int], list[int]]:
        intent = [i for i, ex in enumerate(examples) if ex["q"] == "intent"]
        gate = [i for i, ex in enumerate(examples) if ex["q"] == "gate"]
        return intent, gate

    def _temperature(self, kind: str) -> float:
        """Temperature serving dùng cho câu loại `kind` ("choice" / "noul"), đọc từ decider_config.json."""
        by_type = self.decider_config.get("temperature_by_type") or {}
        return float(by_type.get(kind, self.decider_config.get("temperature", DEFAULT_TEMPERATURE)))

    def evaluate(self, rows: list[dict]) -> dict:
        lps = self.log_probs(rows)
        gold = self._gold(rows)
        probs = [cm.softmax(lp, 1.0) for lp in lps]
        intent, gate = self._split(rows)
        out = {"loss": cm.summarize(gold, probs, [confidence(p) for p in probs])["loss"]}
        for prefix, idx in (("", intent), ("gate_", gate)):
            if idx:
                part = cm.summarize([gold[i] for i in idx], [probs[i] for i in idx], [confidence(probs[i]) for i in idx])
                out.update({f"{prefix}{k}": v for k, v in part.items() if k in ("acc", "macro_f1", "ece")})
        return out

    def finalize(self, val_rows: list[dict], params: dict) -> dict:
        """Temperature riêng cho intent (choice) và gate (noul); ngưỡng tự động của intent; chỉ số từng gate. Chọn trên val."""
        gold = self._gold(val_rows)
        lps = self.log_probs(val_rows)
        intent, gate = self._split(val_rows)
        temps = dict(self.decider_config.get("temperature_by_type") or {})
        summary: dict = {}
        threshold = None
        if intent:
            t = cm.fit_temperature([lps[i] for i in intent], [gold[i] for i in intent])
            temps["choice"] = t
            probs = [cm.softmax(lps[i], t) for i in intent]
            conf = [confidence(p) for p in probs]
            g = [gold[i] for i in intent]
            correct = [max(range(len(p)), key=p.__getitem__) == x for p, x in zip(probs, g)]
            curve = cm.threshold_curve(conf, correct)
            threshold = cm.choose_threshold(curve, params["target_precision"])
            summary.update({"temperature": t, "threshold": threshold, "val_calibrated": cm.summarize(g, probs, conf),
                            "val_curve": cm.thin(curve)})
        if gate:
            t = cm.fit_temperature([lps[i] for i in gate], [gold[i] for i in gate])
            temps["noul"] = t
            summary["temperature_noul"] = t
            for key in self.gates:
                idx = [i for i in gate if val_rows[i]["key"] == key]
                if not idx:
                    continue
                probs = [cm.softmax(lps[i], t) for i in idx]
                g = [gold[i] for i in idx]
                pred = [max(range(2), key=p.__getitem__) for p in probs]
                true = cm.per_label(g, pred, list(NOUL_SLOTS))[1]
                summary[f"gate_{key}"] = {"n": len(idx), "precision": true["precision"], "recall": true["recall"],
                                          "f1": true["f1"], "ece": cm.summarize(g, probs, [max(p) for p in probs])["ece"]}
        config = {**self.decider_config, "temperature_by_type": temps}
        # Khi serve, temperature_by_options thay cho temperature_by_type, sẽ đè temperature vừa chọn.
        config.pop("temperature_by_options", None)
        self.decider_config = config
        self.meta = {"spec": self.spec, "temperature_by_type": temps,
                     "intent_threshold": threshold["threshold"] if threshold else None}
        return summary

    def save(self, out_dir: Path, source_path: str) -> None:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        lm = self.peft.merge_and_unload() if self.peft is not None else self.model.lm
        lm.save_pretrained(str(out_dir))
        self.tok.save_pretrained(str(out_dir))
        # Thư mục vision/ của model gốc không được chép sang, nên tắt phần đọc ảnh.
        write_json(out_dir / CONFIG_FILE, {**self.decider_config, "images": False, "finetuned_from": source_path})
        write_json(out_dir / META_FILE, self.meta)

    # ------------------------------------------------------------ golden

    def _intent_report(self, examples: list[dict], lps: list[list[float]], t: float, threshold) -> dict:
        gold = self._gold(examples)
        probs = [cm.softmax(lp, t) for lp in lps]
        conf = [confidence(p) for p in probs]
        pred = [max(range(len(p)), key=p.__getitem__) for p in probs]
        correct = [p == g for p, g in zip(pred, gold)]
        mistakes = sorted((j for j in range(len(examples)) if not correct[j]), key=lambda j: -conf[j])[:MAX_MISTAKES]
        return {
            "summary": cm.summarize(gold, probs, conf),
            "per_label": cm.per_label(gold, pred, self.intent_keys),
            "confusions": cm.confusions(gold, pred, self.intent_keys),
            "at_threshold": cm.at_threshold(conf, correct, threshold) if threshold is not None else None,
            "curve": cm.thin(cm.threshold_curve(conf, correct)),
            "mistakes": [{"text": examples[j]["row"]["input"], "gold": self.intent_keys[gold[j]],
                          "pred": self.intent_keys[pred[j]], "confidence": conf[j]} for j in mistakes],
        }

    def _gate_report(self, examples: list[dict], lps: list[list[float]], t: float) -> dict:
        out = {}
        for key in self.gates:
            idx = [i for i, ex in enumerate(examples) if ex["key"] == key]
            if not idx:
                continue
            gold = [self._gold([examples[i]])[0] for i in idx]
            probs = [cm.softmax(lps[i], t) for i in idx]
            pred = [max(range(2), key=p.__getitem__) for p in probs]
            true = cm.per_label(gold, pred, list(NOUL_SLOTS))[1]
            wrong = sorted((j for j in range(len(idx)) if pred[j] != gold[j]), key=lambda j: -max(probs[j]))
            out[key] = {
                "summary": cm.summarize(gold, probs, [max(p) for p in probs]),
                "precision": true["precision"], "recall": true["recall"], "f1": true["f1"], "positives": true["n"],
                "mistakes": [{"text": examples[idx[j]]["row"]["input"], "gold": NOUL_SLOTS[gold[j]],
                              "p_true": probs[j][1]} for j in wrong[:MAX_MISTAKES]],
            }
        return out

    def golden(self, rows: list[dict], targets: list[dict], files: RunFiles) -> dict:
        import torch

        report = {"n": len(rows), "models": []}
        for i, target in enumerate(targets):
            files.status("running", message=f"Đang chấm {target['name']} ({i + 1}/{len(targets)})…",
                         done=i, total=len(targets))
            # Mỗi model dùng đúng spec lúc nó được train (model gốc: spec của lần eval).
            self.load(target["path"], {"task_config": target["config"], "params": {}}, trainable=False)
            self.model.eval()
            examples = self.expand(rows)
            lps = self.log_probs(examples)
            intent = [j for j, ex in enumerate(examples) if ex["q"] == "intent"]
            gate = [j for j, ex in enumerate(examples) if ex["q"] == "gate"]
            entry = {"key": target["key"], "name": target["name"], "kind": target["kind"],
                     "threshold": target.get("threshold"), "leaked": target.get("leaked", 0), "summary": None}
            if intent:
                entry.update(self._intent_report([examples[j] for j in intent], [lps[j] for j in intent],
                                                 self._temperature("choice"), target.get("threshold")))
            if gate:
                entry["gates"] = self._gate_report([examples[j] for j in gate], [lps[j] for j in gate],
                                                   self._temperature("noul"))
                if entry["summary"] is None:  # bộ chỉ có gate: xếp hạng theo trung bình các gate
                    parts = [g["summary"] for g in entry["gates"].values()]
                    entry["summary"] = {k: sum(p[k] for p in parts) / len(parts)
                                        for k in ("acc", "macro_f1", "ece", "loss", "mean_confidence")}
                    entry["summary"]["n"] = sum(p["n"] for p in parts)
            report["models"].append(entry)
            del self.model
            torch.cuda.empty_cache()
        return report


def confidence(probs: list[float]) -> float:
    """Cùng công thức với decider.systemone.choice_confidence: phân bố đều -> 0, chắc chắn -> 1."""
    n = len(probs)
    if n <= 1:
        return 1.0
    return max(0.0, min(1.0, (n * max(probs) - 1) / (n - 1)))
