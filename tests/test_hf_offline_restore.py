"""Fork: _hf_offline must restore online mode even when it is the first to
import huggingface_hub.constants (first run, model not cached yet)."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPT = """
import sys
sys.path.insert(0, %r)
assert "huggingface_hub.constants" not in sys.modules
from transcribe_backends import _hf_offline
with _hf_offline():
    pass
import os, huggingface_hub.constants as c
print(c.HF_HUB_OFFLINE, os.environ.get("HF_HUB_OFFLINE"))
""" % ROOT


def test_online_mode_comes_back_after_first_import():
    pytest.importorskip("huggingface_hub")
    env = {k: v for k, v in os.environ.items()
           if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True,
                         text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-2:] == ["False", "None"]
