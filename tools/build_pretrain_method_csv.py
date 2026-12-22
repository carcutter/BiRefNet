#!/usr/bin/env python3
"""Assemble the 3-category dataset for the pretraining-method experiments (baseline / 3 heads /
3 decoders). One combined index with an explicit ``view`` column + a train/val split:

  interior          : index.csv (gold interior shots)                              -> view=interior
  interior_details  : kw2628 closeups + kw2624 refinement + details/old_dataset    -> view=interior_details
  cubemap           : interior_360 cube faces (newdata)                            -> view=cubemap

Split: 90/10, seed 42. interior / interior_details are split per-view at random (images are
independent). cubemap is split at the PANORAMA level (all 6 faces of a pano stay on the same side)
so cube faces of one 360 don't leak across train/val. Writes <out>_train.csv / <out>_test.csv.

All three experiments train on the SAME files/split — only the decoder architecture differs — so the
comparison is fair. Rows missing on disk are dropped at load time by dataset.py.

Outputs live in experiments/pretrain-methods/data/ (not next to index.csv), so image/mask paths are
written ABSOLUTE — relative index.csv paths would no longer resolve against the CSV's own folder.
"""
import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSVD = os.path.join(HERE, 'data', 'interior_segmentation')
EXPD = os.path.join(HERE, 'experiments', 'pretrain-methods', 'data')
ROOTS = [os.path.join(HERE, 'data_link'), HERE, CSVD]


def _resolve(rel):
    if os.path.isabs(rel):
        return rel
    for r in ROOTS:
        c = os.path.join(r, rel)
        if os.path.exists(c):
            return c
    return os.path.join(ROOTS[0], rel)


def _abs(rel):
    return os.path.abspath(_resolve(rel)) if rel else rel


def _present(row):
    ip = row.get('image_path') or row.get('image') or ''
    mp = row.get('mask_path') or row.get('mask') or ''
    return bool(ip) and bool(mp) and os.path.isfile(_resolve(ip)) and os.path.isfile(_resolve(mp))


def _load(name, d=CSVD):
    with open(os.path.join(d, name)) as f:
        return list(csv.DictReader(f))


DETAIL_KEYS = ('kw2628_interior_segmentation_closeups',
               'kw2624_interior_segmentation_refinement',
               'details/old_dataset')


def collect():
    interior = _load('index.csv')
    for r in interior:
        r['view'] = 'interior'

    dcn = _load('details_closeup_newdata.csv')
    details = [r for r in dcn if any(k in (r.get('dataset') or '') for k in DETAIL_KEYS)]
    for r in details:
        r['view'] = 'interior_details'

    cube = _load('ft_decoder_cubemap_newdata.csv', EXPD)
    for r in cube:
        r['view'] = 'cubemap'
    return interior, details, cube


def _pano_stem(image_path):
    base = os.path.basename(image_path)
    return base.split('__cubemap')[0] if '__cubemap' in base else os.path.splitext(base)[0]


def split_random(rows, val_frac, seed):
    idx = np.arange(len(rows))
    np.random.default_rng(seed).shuffle(idx)
    n_val = int(round(len(rows) * val_frac))
    val = set(idx[:n_val].tolist())
    return [r for i, r in enumerate(rows) if i not in val], [r for i, r in enumerate(rows) if i in val]


def split_by_pano(rows, val_frac, seed):
    panos = sorted({_pano_stem(r.get('image_path') or r.get('image') or '') for r in rows})
    order = np.arange(len(panos))
    np.random.default_rng(seed).shuffle(order)
    n_val = int(round(len(panos) * val_frac))
    val_panos = {panos[i] for i in order[:n_val].tolist()}
    train = [r for r in rows if _pano_stem(r.get('image_path') or r.get('image') or '') not in val_panos]
    val = [r for r in rows if _pano_stem(r.get('image_path') or r.get('image') or '') in val_panos]
    return train, val, len(panos), len(val_panos)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(EXPD, 'pretrain_method_3cat.csv'))
    ap.add_argument('--val', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--present-only', action='store_true',
                    help='Drop rows missing on disk when writing (default keeps them; dataset.py drops at load).')
    args = ap.parse_args()

    interior, details, cube = collect()
    sets = {'interior': interior, 'interior_details': details, 'cubemap': cube}

    print('Category totals (CSV rows / present on disk):')
    for v, rows in sets.items():
        print('  {:16s} {:6d} / {:6d}'.format(v, len(rows), sum(_present(r) for r in rows)))

    if args.present_only:
        sets = {v: [r for r in rows if _present(r)] for v, rows in sets.items()}

    # overlap check across categories (by filename stem)
    stems = {v: Counter(os.path.splitext(os.path.basename(r.get('image_path') or r.get('image') or ''))[0]
                        for r in rows) for v, rows in sets.items()}
    for a in sets:
        for b in sets:
            if a < b:
                ov = set(stems[a]) & set(stems[b])
                if ov:
                    print('  [warn] {} ∩ {} overlap: {} stems'.format(a, b, len(ov)))

    tr_i, va_i = split_random(sets['interior'], args.val, args.seed)
    tr_d, va_d = split_random(sets['interior_details'], args.val, args.seed + 1)
    tr_c, va_c, n_pano, n_vpano = split_by_pano(sets['cubemap'], args.val, args.seed + 2)

    train = tr_i + tr_d + tr_c
    val = va_i + va_d + va_c

    fields = ['image_path', 'mask_path', 'wheel_boxes', 'dataset', 'view']
    base, ext = os.path.splitext(args.out)

    def write(path, rows):
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            for r in rows:
                w.writerow({**r, 'image_path': _abs(r.get('image_path') or r.get('image') or ''),
                            'mask_path': _abs(r.get('mask_path') or r.get('mask') or '')})

    write(base + '_train' + ext, train)
    write(base + '_test' + ext, val)
    write(args.out, train + val)

    print('\ncubemap pano-level split: {} panos -> {} val panos'.format(n_pano, n_vpano))
    print('TRAIN {:6d}  {}'.format(len(train), dict(sorted(Counter(r['view'] for r in train).items()))))
    print('VAL   {:6d}  {}'.format(len(val), dict(sorted(Counter(r['view'] for r in val).items()))))
    print('  -> {}'.format(base + '_train' + ext))
    print('  -> {}'.format(base + '_test' + ext))
    print('  -> {} (combined)'.format(args.out))


if __name__ == '__main__':
    main()
