import csv, hashlib, json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT
OUT = ROOT/'experiments/ptbxl_attention/data'

WINDOWS = {
    '100hz': [40, 80, 100],
    '500hz': [40, 80],
}

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

manifest = []
for rate_key, windows in WINDOWS.items():
    rate_dir = f'ptbXL{rate_key.upper()}'
    rate_hz = int(rate_key.replace('hz',''))
    for win_ms in windows:
        points = int(rate_hz * win_ms / 1000)
        token_dim = 12 * points
        win_dir = OUT/rate_key/f'tokens_{win_ms}ms'
        win_dir.mkdir(parents=True, exist_ok=True)
        meta = {'rate_hz': rate_hz, 'window_ms': win_ms, 'points_per_token': points,
                'token_dim': token_dim, 'token_order': 'time-major within window, then 12 leads',
                'normalization': 'none (source splits already normalized using Train statistics)',
                'splits': {}}
        for split in ['train','val','test']:
            src = SRC/f'example/{rate_dir}/dataFiles/{split}.pt'
            d = torch.load(src, map_location='cpu', weights_only=False)
            x = d['x']
            n, t, c = x.shape
            if c != 12 or t % points != 0:
                raise ValueError(f'{src}: shape {tuple(x.shape)} not divisible by {points}')
            L = t // points
            x2 = x.reshape(n, L, points, 12).reshape(n, L, points * 12).contiguous()
            out = win_dir/f'{split}.pt'
            torch.save({'x': x2, 'y': d['y'], 'ecg_id': d['ecg_id'], 'patient_id': d['patient_id']}, out)
            label_counts = d['y'].sum(dim=0).tolist()
            meta['splits'][split] = {
                'source_file': str(src.relative_to(ROOT)),
                'source_shape': [n, t, c],
                'tokenized_shape': [n, L, token_dim],
                'effective_tokens': L,
                'n_samples': n,
                'n_patients': int(d['patient_id'].unique().numel()),
                'label_counts': label_counts,
                'source_sha256': sha(src),
                'tokenized_sha256': sha(out),
            }
            manifest.append({
                'rate_hz': rate_hz, 'window_ms': win_ms, 'points_per_token': points,
                'token_dim': token_dim, 'effective_tokens': L, 'split': split,
                'n_samples': n, 'n_patients': int(d['patient_id'].unique().numel()),
                'label_NORM': int(label_counts[0]), 'label_MI': int(label_counts[1]),
                'label_STTC': int(label_counts[2]), 'label_CD': int(label_counts[3]),
                'label_HYP': int(label_counts[4]),
                'source_file': str(src.relative_to(ROOT)),
                'tokenized_file': str(out.relative_to(ROOT)),
                'source_sha256': sha(src), 'tokenized_sha256': sha(out),
            })
        (win_dir/'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        print(rate_key, win_ms, 'ms ->', meta['splits']['train']['tokenized_shape'])

with open(OUT/'TOKENIZATION_MANIFEST.csv','w',newline='',encoding='utf-8') as f:
    fields = list(manifest[0].keys())
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader(); w.writerows(manifest)
print('manifest rows', len(manifest))
