# Runtime protocol v2

Hợp đồng giữa **model-platform** (giao diện, dataset, prompt, build, hàng đợi) và **runtime fine-tune** (thuật toán
train và chấm). Hai bên chỉ trao đổi qua **một thư mục chạy** và **một lệnh**, không import code của nhau. Runtime nào
làm đúng tài liệu này thì platform dùng được.

Phía platform là `backend/finetune/connector.py` (interface `RuntimeConnector`). Phía runtime nằm trong cùng repo, thư mục
`runtime/finetune/`: `run.py` + `finetune_runtime/runner.py` (luồng train / chấm chung) + `finetune_runtime/techniques/<task>.py`
(phần riêng của từng loại fine-tune). Hai phía vẫn chỉ nói chuyện qua tài liệu này, không import code của nhau.

## Lệnh

```
python run.py train <task> <run_dir>
python run.py eval  <task> <run_dir>
python run.py --list
```

- `<task>`: loại fine-tune, vd. `decider`.
- `<run_dir>`: thư mục chạy (đường dẫn nhìn từ phía runtime). Platform ghi đầu vào trước khi gọi lệnh.
- Log in ra stdout/stderr, platform hiện ở trang Log.
- Kết quả thật (thành công hay lỗi) đọc từ `status.json`, không dựa vào mã thoát.
- `python run.py --list`: in ra các task runtime hỗ trợ, mỗi dòng một id (tiện kiểm tra cài đặt; không thuộc hợp đồng).
- Mã thoát 2 nghĩa là sai cú pháp (thiếu tham số, lệnh lạ như `python run.py foo x y`). Khi đó runtime chưa biết
  `<run_dir>` nên **không ghi `status.json`**.

## Train

### Đầu vào (platform ghi)

| File | Nội dung |
| --- | --- |
| `job.json` | `{"protocol": 2, "id", "task", "base_path", "output_dir", "params", "task_config"}` |
| `train.jsonl` | Dòng "như thật": dữ liệu thô + nhãn, **chưa ghép prompt** (decider: `{"input", "history", "intent", "gates": {key: bool}}`) |
| `val.jsonl` | Mẫu val, cùng định dạng, không trùng dòng với train |

- `base_path`: model gốc (hoặc checkpoint để train tiếp), đường dẫn phía runtime.
- `output_dir`: nơi runtime lưu checkpoint tốt nhất khi xong.
- `params`: tham số chung (`lr`, `epochs`, `batch_size`, `grad_accum`, `eval_every`, `warmup_ratio`, `weight_decay`,
  `max_grad_norm`, `log_every`, `seed`, `gradient_checkpointing`) cộng tham số riêng của loại fine-tune.
- `task_config`: cấu hình riêng của loại, rút từ build (vd. decider: spec bên dưới).

**Decider: `task_config` là spec của bộ quyết định** (platform lấy từ kho prompt, đủ nội dung và phiên bản):

```json
{"system":  {"name": "cskh", "version": 3, "text": "...", "intent_question": ""},
 "intents": [{"key": "thanh_toan", "name": "thanh_toan", "version": 5, "policy": "..."}],
 "gates":   [{"key": "lua_dao", "name": "lua_dao", "version": 2, "policy": "...", "question": ""}]}
```

**Ghép prompt là việc của runtime** (cùng một code cho train, eval và serving). Decider (`finetune_runtime/techniques/decider.py`):

- state = system + policy các intent + policy các gate (giống hệt mọi request, đặt đầu để serving cache được)
  + lịch sử + câu người dùng;
- câu hỏi intent: `choice`, lựa chọn chỉ ghi tên intent; mỗi gate: một câu `noul`;
- mỗi dòng thành một mẫu intent (nếu có nhãn) + một mẫu cho mỗi gate có nhãn; lúc train xáo thứ tự lựa chọn.

### Đầu ra (runtime ghi)

**`status.json`**: trạng thái hiện tại, ghi đè liên tục.

```json
{"state": "training", "step": 120, "total_steps": 400, "epoch": 0.6, "eta": 310.5, "message": "Epoch 1/2"}
```

`state` đi theo thứ tự: `starting` → `loading` → `training` / `evaluating` → `finalizing` → `saving` → `done`.
Có lỗi ở bất kỳ bước nào thì `state = "error"`, kèm `message` (và `traceback` nếu có).

**`metrics.jsonl`**: mỗi dòng một sự kiện, chỉ ghi thêm vào cuối file.

| `kind` | Khi nào | Khoá |
| --- | --- | --- |
| `start` | Bắt đầu train | `total_steps`, `steps_per_epoch`, `n_train`, `n_val` |
| `train` | Mỗi `log_every` bước | `step`, `epoch`, `loss`, `lr`, `grad_norm`, `samples_per_s`, `vram_gb` |
| `eval` | Mỗi `eval_every` bước (và bước 0) | `step`, `epoch`, `best`, `loss` + chỉ số riêng của loại (vd. `acc`, `macro_f1`, `ece`) |
| `final` | Sau khi lưu checkpoint | `best_step`, `best_eval_loss`, `train_seconds` + tóm tắt riêng (vd. decider: `threshold`) |

Mọi dòng có thêm `time` (epoch seconds). Platform chỉ vẽ `loss` của dòng `train` và `eval`; mọi khoá số khác được
chuyển sang MLflow với tiền tố theo `kind` (`train_lr`, `eval_acc`, `final_threshold_threshold`…), nên runtime
thêm chỉ số mới thì không phải sửa platform.

**Checkpoint** ở `output_dir`. Platform chạy thử checkpoint bằng runtime serving khai báo trong `model_entry` của
loại fine-tune (vd. decider: `strands-decider serve`).

## Eval

### Đầu vào

| File | Nội dung |
| --- | --- |
| `eval.json` | `{"protocol": 2, "targets": [...]}`: mỗi target `{"key", "name", "kind": "base" \| "adapter", "path", "config", "threshold", "leaked"}` |
| `golden.jsonl` | Tập chấm, cùng định dạng mẫu với `train.jsonl` |

(model-platform trước giờ vẫn ghi `"protocol": 2` cho `eval.json`, bản ghi `1` trong tài liệu cũ là nhầm.)

### Đầu ra

- `status.json`: như train, kết thúc bằng `done` hoặc `error`.
- `report.json`: báo cáo do loại fine-tune tự định nghĩa, giao diện của loại đó biết cách vẽ
  (vd. decider: chỉ số từng model và kết quả từng câu).

## Loại `chat_sft` (LoRA / QLoRA cho model chat)

Runtime: `finetune_runtime/techniques/chat_sft.py` (transformers + peft + bitsandbytes, vòng train chung, không dùng Trainer / trl).

- Dòng `train.jsonl` / `val.jsonl` / `golden.jsonl`: `{"messages": [{"role": "system"|"user"|"assistant", "content": str}, ...], "dataset": str}`;
  system tuỳ chọn ở đầu, user / assistant xen kẽ, kết thúc bằng assistant. System chung của build đã được chèn sẵn vào `messages`.
- `task_config`: `{"system": {"name", "version", "selected_by", "text"} | null}`, chỉ để ghi lại, runtime không ghép thêm gì.
- Runtime render cả hội thoại một lần bằng chat template của chính model, tìm content từng lượt assistant trong chuỗi
  (theo offset ký tự) và chỉ tính loss trên các token đó cộng token kết thúc lượt (vd. `<|im_end|>`). Không phụ thuộc
  việc template đổi phần lượt cũ (vd. Qwen3 bỏ `<think>`). Không tìm thấy content thì báo lỗi rõ ràng.
  Khi sinh lúc chấm golden, runtime truyền `enable_thinking=False` cho template.
- Xem trước chat template: `runtime/finetune/render_chat.py` (đứng riêng, không thuộc lệnh train / eval) đọc stdin
  `{"model_path", "messages"}`, render bằng `apply_chat_template` như lúc train và in một dòng JSON
  `{"text", "learned": [[start, end]...], "last_only": [[start, end]]}`: các đoạn tính loss với `train_on` =
  `all_assistant` / `last_assistant` (đã gồm token kết thúc lượt), theo đơn vị UTF-16 của `text`, dùng chung logic
  tìm đoạn với `chat_data.py`. Lỗi thì in `{"error": "..."}` và thoát mã 1. Backend gọi qua `POST /api/finetune/render`.
- Tham số riêng (ngoài tham số chung):

  | key | giá trị | ghi chú |
  | --- | --- | --- |
  | `method` | `lora` (mặc định) \| `qlora` | lora: bf16; qlora: model gốc 4-bit nf4, double quant, tính bf16 (cần bitsandbytes) |
  | `lora_r`, `lora_alpha`, `lora_dropout` | 16, 32, 0.05 | |
  | `target_modules` | `all_linear` \| `attention` | `attention` = q/k/v/o_proj |
  | `max_length` | 2048 | token; mẫu dài hơn bị cắt, mẫu không còn token nào để học thì bỏ |
  | `train_on` | `all_assistant` \| `last_assistant` | |
  | `eval_batch_size` | 8 | |
  | `max_new_tokens` | 512 | độ dài sinh khi chấm golden |

- Chỉ số: dòng `eval` có `loss` (CE trung bình theo token được học) và `ppl = exp(loss)`; dòng `final` có `n_truncated`
  (số mẫu bị cắt vì `max_length`) và `n_dropped` (số mẫu bỏ vì không còn gì để học).
- Checkpoint (`output_dir`): thư mục adapter PEFT (`adapter_config.json`, `adapter_model.safetensors`), tokenizer và
  `chat_sft_info.json` (`method`, `base_path`, `max_length`, `train_on`, `eval_batch_size`, `max_new_tokens`, `lora`).
  Không gộp vào trọng số; chạy bằng vLLM `--enable-lora` trên model gốc.
- Eval: `eval.json` không mang tham số train, nên runtime lấy `method` và `max_new_tokens` từ `chat_sft_info.json` của adapter
  đầu tiên (model gốc nạp cùng cách để so công bằng; không có adapter thì `lora` / 512). Sinh greedy từ
  `apply_chat_template(prompt, add_generation_prompt=True)`. `report.json`:

```json
{"task": "chat_sft",
 "models": [{"key", "name", "kind": "base" | "adapter", "leaked",
             "summary": {"rouge_l": 0.42, "exact": 0.1, "avg_words": 37.5, "n": 50}}],
 "rows": [{"prompt": [{"role", "content"}], "reference": "câu trả lời mẫu",
           "outputs": {"<key>": "câu model sinh"},
           "scores": {"<key>": {"rouge_l": 0.5, "exact": false}}}]}
```

`rouge_l`: F1 theo LCS trên từ (chữ thường, bỏ dấu câu, giữ dấu tiếng Việt), 0-1. `exact`: khớp sau chuẩn hoá.

## Dừng

Platform yêu cầu dừng bằng SIGINT, sau 5 giây chưa thoát thì SIGKILL. Runtime dừng ngay, ghi `status.json` với
`state = "error"` (platform tự đổi thành `stopped`), không cần lưu checkpoint. Platform xoá `output_dir` của lần train
dừng giữa chừng hoặc lỗi.

## Phiên bản

- `protocol` trong `job.json` / `eval.json` là số phiên bản của tài liệu này.
- Thêm khoá mới (không bắt buộc) thì giữ nguyên số. Bên đọc phải bỏ qua khoá không biết.
- Đổi tên, bỏ, hoặc đổi nghĩa một khoá thì tăng số phiên bản.
- Runtime từ chối `protocol` lớn hơn bản nó hiểu (hiện là 2): ghi `status.json` với `state = "error"` kèm thông báo.
  Thiếu khoá `protocol` thì coi như 2. Hằng số nằm ở `finetune_runtime/protocol.py` (`PROTOCOL_VERSION`).
