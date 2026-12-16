"""Exercise launcher flags without starting a GPU process or reading a user's .env."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("profile,free,accelerated", [
    ("dflash2", 28000, True),
    ("dflash2", 22500, False),
    ("graph", 28000, False),
    ("eager", 28000, False),
    ("flashinfer", 28000, False),
])
def test_profile(tmp_path, profile, free, accelerated):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("local-model", "load-env.sh", "run-vllm.sh"):
        shutil.copy2(ROOT / "scripts" / name, scripts / name)
    shutil.copy2(ROOT / "local-env", tmp_path)
    shutil.copy2(ROOT / ".env.example", tmp_path / ".env")
    with (tmp_path / ".env").open("a") as config:
        config.write(f"\nMOSS_ASR_PROFILE={profile}\n")
    for name in ("moss-dflash2-full/config.json", "moss-dflash2-full/model.safetensors",
                 "MOSS-Transcribe-Diarize/config.json"):
        path = tmp_path / "models" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    venv = tmp_path / ".venv-vllm"
    model = venv / "lib/python3.12/site-packages/vllm/model_executor/models/moss_transcribe_diarize.py"
    model.parent.mkdir(parents=True)
    model.write_text("SupportsEagle3")
    (venv / "bin").mkdir()
    for command, body in (("nvidia-smi", f"echo {free}"), ("vllm", 'printf "%s\\n" "$@"')):
        file = venv / "bin" / command
        file.write_text("#!/bin/bash\n" + body)
        file.chmod(0o755)
    env = {"HOME": str(tmp_path), "PATH": os.defpath}
    flags = subprocess.check_output([scripts / "local-model", "vllm"], text=True, env=env).splitlines()
    assert flags[flags.index("--dtype") + 1] == "bfloat16"
    assert "--quantization" not in flags
    assert ("--enforce-eager" in flags) == (profile == "eager")
    assert ("--speculative-config" in flags) == accelerated
    assert ("FLASHINFER" in flags) == (accelerated or profile == "flashinfer")
    assert flags[flags.index("--gpu-memory-utilization") + 1] == ("0.76" if accelerated else "0.60")
    if accelerated:
        spec = json.loads(flags[flags.index("--speculative-config") + 1])
        assert spec["num_speculative_tokens"] == 7
        assert spec["method"] == "dflash"
        assert spec["model"].endswith("/moss-dflash2-full")
