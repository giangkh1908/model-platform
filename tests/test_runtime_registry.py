"""Registry kỹ thuật: id khớp khoá, import không kéo theo torch."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from finetune_runtime.technique import Technique
from finetune_runtime.techniques import TECHNIQUES
from finetune_runtime.techniques.decider import DeciderTechnique

ROOT = Path(__file__).resolve().parent.parent / "runtime" / "finetune"


def test_decider_registered():
    assert "decider" in TECHNIQUES


def test_ids_match_keys_and_subclass():
    for key, cls in TECHNIQUES.items():
        assert cls.id == key
        assert issubclass(cls, Technique)


def test_decider_instantiable():
    assert isinstance(DeciderTechnique(), Technique)


def test_import_does_not_pull_torch():
    code = "import sys, finetune_runtime.techniques; print('torch' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"
