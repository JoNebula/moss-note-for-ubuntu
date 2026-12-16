"""Install exact Hugging Face revisions and verify files before loading any code."""
import argparse
from hashlib import file_digest
import json
import subprocess
from urllib.parse import quote
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / 'models.lock.json').read_text())


def verify(path, expected):
    with path.open('rb') as handle:
        if file_digest(handle, 'sha256').hexdigest() != expected:
            raise RuntimeError(f'Checksum mismatch: {path}')


def fetch(key, offline):
    spec = LOCK[key]
    folder = ROOT / 'models' / spec['folder']
    for name, digest in spec['files'].items():
        path = folder / name
        if not offline and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{quote(name)}"
            part = path.with_name(path.name + '.part')
            print('Downloading', path.name, flush=True)
            subprocess.run(['wget', '--progress=dot:giga', '-c', '-T', '45', '-t', '4', '-O', str(part), url], check=True)
            try:
                verify(part, digest)
            except RuntimeError:
                part.unlink()
                raise
            part.replace(path)
        else:
            verify(path, digest)
    print('Verified', spec['repo'], spec['revision'])
    return folder


def prepare_draft(folder):
    # A 131072-token sliding window covers every token within our 98304 cap.
    # A single cache group avoids vLLM padding 5 draft layers to 28.
    config = json.loads((folder / 'config.json').read_text())
    layers = config['transformer_layer_config']
    if layers['sliding_window'] < 98304 or config['sliding_window_non_causal']:
        raise ValueError('Unexpected attention configuration')
    layers.update(layer_types=['full_attention'] * len(layers['layer_types']),
                  use_sliding_window=False, sliding_window=None)
    target = folder.with_name('moss-dflash2-full')
    target.mkdir(exist_ok=True)
    (target / 'config.json').write_text(json.dumps(config, indent=2))
    for name in ('model.safetensors', 'LICENSE'):
        link = target / name
        if not link.is_symlink():
            link.symlink_to(Path('..') / folder.name / name)
        if link.resolve() != (folder / name).resolve():
            raise RuntimeError(f'Unexpected model link: {link}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--basalt', action='store_true', help='Only install the Basalt NVFP4 pack')
    parser.add_argument('--offline', action='store_true', help='Verify existing files locally')
    args = parser.parse_args()
    if args.basalt:
        fetch('basalt', args.offline)
    else:
        fetch('moss', args.offline)
        prepare_draft(fetch('draft', args.offline))
