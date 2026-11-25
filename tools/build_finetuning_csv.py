#!/usr/bin/env python3
"""Build data/interior_segmentation/finetuning.csv — the STAGE-2 set (frozen encoder + per-view
decoders) for interior / interior_details / cubemap.

  split=train/val : the same rows and stage-1 train/val marks as pretraining.csv (3 views only)
  split=test      : the untouched source test splits (experiments/broad-pretraining/data/broad_pretrain_test.csv)

Extra column `old_encoder_seen` (yes/no): whether the OLD heads encoder (pretrain-method-heads,
trained on experiments/pretrain-methods/data/pretrain_method_3cat_train.csv with a different random
split) trained on this image. 360 rows count as seen if the old encoder trained on ANY face of the
same panorama. Compare encoders on test rows with old_encoder_seen=no — the new broad encoder never
trained on any test row, so only that subset is unseen by both.

    uv run python tools/build_finetuning_csv.py
"""
import csv
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIEWS = ('interior', 'interior_details', 'cubemap')
FIELDS = ['image_path', 'mask_path', 'dataset', 'view', 'split', 'old_encoder_seen']


def _stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def _key(r):
    """Identity used for leakage: panorama id for any 360 row, filename stem otherwise."""
    is360 = r['dataset'].startswith('interior_360') or r['view'] == 'cubemap'
    return ('pano', _stem(r['image_path']).split('__cubemap')[0]) if is360 else ('img', _stem(r['image_path']))


def main():
    old_train = list(csv.DictReader(open(os.path.join(ROOT, 'experiments/pretrain-methods/data/pretrain_method_3cat_train.csv'))))
    for r in old_train:
        r.setdefault('dataset', '')
    seen = {_key(r) for r in old_train}

    stage1 = list(csv.DictReader(open(os.path.join(ROOT, 'data/interior_segmentation/pretraining.csv'))))
    test = list(csv.DictReader(open(os.path.join(ROOT, 'experiments/broad-pretraining/data/broad_pretrain_test.csv'))))
    rows = [dict(r) for r in stage1 + test if r['view'] in VIEWS]
    assert all(r['split'] in ('train', 'val', 'test') for r in rows)
    for r in rows:
        r['old_encoder_seen'] = 'yes' if _key(r) in seen else 'no'

    out = os.path.join(ROOT, 'data/interior_segmentation/finetuning.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

    c = Counter((r['view'], r['split']) for r in rows)
    cl = Counter(r['view'] for r in rows if r['split'] == 'test' and r['old_encoder_seen'] == 'no')
    print('{:17s} {:>6s} {:>5s} {:>5s} {:>11s}'.format('view', 'train', 'val', 'test', 'clean test'))
    for v in VIEWS:
        print('{:17s} {:6d} {:5d} {:5d} {:11d}'.format(v, c[(v, 'train')], c[(v, 'val')], c[(v, 'test')], cl[v]))
    t = Counter(r['split'] for r in rows)
    print('{:17s} {:6d} {:5d} {:5d} {:11d}'.format('TOTAL', t['train'], t['val'], t['test'], sum(cl.values())))
    print('-> ' + out)


if __name__ == '__main__':
    main()
