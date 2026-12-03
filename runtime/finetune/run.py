"""Entry point của runtime fine-tune (protocol v2); model-platform gọi file này trong WSL.

  python run.py train <task> <run_dir>   train theo job.json, ghi metrics.jsonl / status.json
  python run.py eval  <task> <run_dir>   chấm golden theo eval.json, ghi report.json
  python run.py --list                   in id các kỹ thuật có sẵn
"""

from __future__ import annotations

import os
import sys

from finetune_runtime.cli import main

if __name__ == "__main__":
    code = main(sys.argv[1:])
    if code:
        sys.stdout.flush()
        sys.stderr.flush()
        # Thoát ngay kể cả khi còn luồng nền của torch/CUDA (sau SIGINT), nếu không tiến trình có thể treo.
        os._exit(code)
