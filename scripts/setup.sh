#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    ""|--asr-only) ;;
    *) echo "Usage: $0 [--asr-only]" >&2; exit 2 ;;
esac
for tool in uv python3.12 ffmpeg ffprobe wget gcc g++ nvidia-smi; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
uv sync --frozen --python 3.12
if [[ ! -x .venv-vllm/bin/python ]]; then uv venv --python 3.12 .venv-vllm; fi
uv pip install --python .venv-vllm/bin/python -r requirements-gpu.txt
uv pip check --python .venv-vllm/bin/python
cuda=.venv-vllm/lib/python3.12/site-packages/nvidia/cu13
[[ -x "$cuda/bin/nvcc" && -f "$cuda/lib/libcudart.so.13" ]]
[[ -e "$cuda/lib64" ]] || ln -s lib "$cuda/lib64"
[[ -e "$cuda/lib/libcudart.so" ]] || ln -s libcudart.so.13 "$cuda/lib/libcudart.so"
.venv/bin/python scripts/moss-spec-interface.py
.venv-vllm/bin/python scripts/models.py
mkdir -p logs data
if [[ ! -e .env ]]; then
    install -m 600 .env.example .env
    if [[ ${1:-} == --asr-only ]]; then sed -i 's/^MOSS_Q4=1$/MOSS_Q4=0/' .env; fi
fi
if [[ ${1:-} != --asr-only ]]; then
    scripts/setup-basalt
    if grep -qx MOSS_Q4=0 .env; then echo 'Existing .env preserved. Set MOSS_Q4=1 to enable Basalt.'; fi
fi
echo 'Ready. Run ./scripts/desktop or ./scripts/desktop --register'
