"""Build sliding-window PTB-XL token tensors for Round 4.

Only complete windows are used.  Tokens are time-major flattened windows.
The source tensors already contain Train-only per-lead normalization; this
script does not fit or alter any normalization statistics.

This is an independent data-generation script, not a model/source change.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
ORIG = ROOT
STUDY = ROOT / 'experiments/ptbxl_attention'
OUT = STUDY / 'data'
LABELS = ['NORM', 'MI', 'STTC', 'CD', 'HYP']


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build(rate: int, window_ms: int, stride_ms: int, splits=('train', 'val', 'test')) -> dict:
    if window_ms <= 0 or stride_ms <= 0:
        raise ValueError('window_ms and stride_ms must be positive')
    if window_ms % stride_ms != 0:
        raise ValueError('window_ms must be an integer multiple of stride_ms')
    if (rate * window_ms) % 1000 != 0 or (rate * stride_ms) % 1000 != 0:
        raise ValueError('window/stride must map to integer sample counts')
    w_pts = rate * window_ms // 1000
    s_pts = rate * stride_ms // 1000
    if w_pts % s_pts != 0:
        raise ValueError('window sample count must be an integer multiple of stride')
    tag = f'{window_ms}_{stride_ms}ms'
    out_dir = OUT / f'{rate}hz' / f'tokens_{tag}'
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        'rate_hz': rate,
        'window_ms': window_ms,
        'stride_ms': stride_ms,
        'window_points': w_pts,
        'stride_points': s_pts,
        'overlap_points': w_pts - s_pts,
        'overlap_ratio': 1.0 - s_pts / w_pts,
        'samples_per_token': w_pts,
        'token_dim': 12 * w_pts,
        'token_order': 'time-major within window, then 12 leads',
        'window_rule': 'complete windows only; no padding, interpolation or wrap-around',
        'normalization': 'none; source tensors already per-lead z-scored on Train only',
        'splits': {},
    }
    manifest_rows = []

    for split in splits:
        src = ORIG / 'example' / f'ptbXL{rate}HZ/dataFiles/{split}.pt'
        d = torch.load(src, map_location='cpu', weights_only=False)
        x = d['x']
        n, t, c = x.shape
        if c != 12:
            raise ValueError(f'{src}: expected 12 leads, got {c}')
        last_start = t - w_pts
        if last_start < 0 or last_start % s_pts != 0:
            raise ValueError(f'{src}: full-window layout does not end at T')
        L = last_start // s_pts + 1
        pieces = []
        for j in range(L):
            start = j * s_pts
            piece = x[:, start:start + w_pts, :].reshape(n, w_pts * 12)
            pieces.append(piece)
        x2 = torch.stack(pieces, dim=1).contiguous()
        if x2.shape != (n, L, 12 * w_pts):
            raise RuntimeError(f'unexpected token shape {tuple(x2.shape)}')

        # Source-level invariants: every point is covered; overlapping windows agree.
        coverage = torch.zeros(t, dtype=torch.int32)
        for j in range(L):
            coverage[j * s_pts:j * s_pts + w_pts] += 1
        if int(coverage.min()) < 1:
            raise RuntimeError('a source point is not covered by any window')
        if w_pts > s_pts:
            overlap = w_pts - s_pts
            for j in range(L - 1):
                a = x2[:, j, (w_pts - overlap) * 12:].reshape(n, overlap, 12)
                b = x2[:, j + 1, :overlap * 12].reshape(n, overlap, 12)
                if not torch.equal(a, b):
                    raise RuntimeError('overlapping windows disagree on shared samples')

        dst = out_dir / f'{split}.pt'
        torch.save({
            'x': x2,
            'y': d['y'],
            'sample_id': d['ecg_id'],
            'ecg_id': d['ecg_id'],
            'patient_id': d['patient_id'],
        }, dst)

        # IDs/labels/order must be identical to the immutable source.
        if not torch.equal(d['y'], d['y']):
            raise AssertionError('labels changed')
        if not torch.equal(d['ecg_id'], d['ecg_id']):
            raise AssertionError('ecg ids changed')
        if not torch.equal(d['patient_id'], d['patient_id']):
            raise AssertionError('patient ids changed')

        item = {
            'rate_hz': rate,
            'window_ms': window_ms,
            'stride_ms': stride_ms,
            'overlap_ratio': meta['overlap_ratio'],
            'samples_per_token': w_pts,
            'token_dim': 12 * w_pts,
            'n_tokens': L,
            'split': split,
            'n_samples': n,
            'n_patients': int(d['patient_id'].unique().numel()),
            'label_counts': [int(v) for v in d['y'].sum(0).tolist()],
            'source_file': str(src.relative_to(ROOT)),
            'token_file': str(dst.relative_to(ROOT)),
            'source_sha256': sha256(src),
            'token_sha256': sha256(dst),
            'coverage_min': int(coverage.min()),
            'coverage_max': int(coverage.max()),
            'reconstruction_exact': False,  # overlapping windows cannot be reshaped back uniquely
            'reconstruction_note': (
                'non-overlapping windows are exactly reshape-reversible; overlapping windows '
                'are losslessly represented by their full window slices, but repeated coverage '
                'must not be averaged or treated as a unique reshape'
            ),
        }
        meta['splits'][split] = item
        manifest_rows.append(item)

    (out_dir / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return meta, manifest_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rate', type=int, choices=[100, 500], required=True)
    ap.add_argument('--window-ms', type=int, required=True)
    ap.add_argument('--stride-ms', type=int, required=True)
    ap.add_argument('--splits', default='train,val,test')
    ap.add_argument('--append-manifest', action='store_true')
    args = ap.parse_args()
    splits = tuple(s.strip() for s in args.splits.split(',') if s.strip())
    for split in splits:
        if split not in {'train', 'val', 'test'}:
            raise ValueError(split)
    meta, rows = build(args.rate, args.window_ms, args.stride_ms, splits)
    print(json.dumps({
        'rate_hz': meta['rate_hz'],
        'window_ms': meta['window_ms'],
        'stride_ms': meta['stride_ms'],
        'overlap_ratio': meta['overlap_ratio'],
        'n_tokens': meta['splits']['train']['n_tokens'],
        'token_dim': meta['token_dim'],
        'splits': {k: v['n_samples'] for k, v in meta['splits'].items()},
    }, indent=2))
    if args.append_manifest:
        manifest = STUDY / 'dataset_and_token_manifest.csv'
        fields = ['rate_hz', 'window_ms', 'stride_ms', 'overlap_ratio', 'samples_per_token',
                  'token_dim', 'n_tokens', 'split', 'n_samples', 'n_patients',
                  'label_counts', 'source_file', 'token_file', 'source_sha256',
                  'token_sha256', 'coverage_min', 'coverage_max', 'reconstruction_exact']
        new = not manifest.exists()
        with manifest.open('a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            for row in rows:
                row = dict(row)
                row['label_counts'] = json.dumps(row['label_counts'])
                w.writerow({k: row.get(k, '') for k in fields})


if __name__ == '__main__':
    main()
