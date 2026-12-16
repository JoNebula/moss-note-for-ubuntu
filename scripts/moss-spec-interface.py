"""Expose the existing Qwen3 decoder's auxiliary layers to vLLM's DFlash runner."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=root/'.venv-vllm/lib/python3.12/site-packages/vllm/model_executor/models/moss_transcribe_diarize.py'
s=p.read_text()
if 'SupportsEagle3' not in s:
 assert s.count('    SupportsMultiModal,')==2
 assert 'return self.language_model(' in s
 s=s.replace('    SupportsMultiModal,','    SupportsMultiModal,\n    SupportsEagle3,')
 compile(s,str(p),'exec')
 tmp=p.with_suffix('.patched')
 tmp.write_text(s)
 tmp.replace(p)
