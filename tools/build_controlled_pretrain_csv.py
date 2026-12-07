#!/usr/bin/env python3
"""Data for the controlled "more data" pretraining comparison (experiments/controlled-data-pretraining).

Two stage-1 sets that differ ONLY in the extra interior data, both carved from
data/interior_segmentation/pretraining.csv (so neither touches the untouched test split):

  A (old sources): interior from the 5 gold folders the old heads encoder used
                   (kw2552, kw2604, kw2610, kw2614, kw2616) + interior_details + cubemap
  B (more data)  : A + the other gold folders (kw2618, kw2622, kw2626) + equirect panoramas
Exterior details are left out (3 views). Both share ONE val set: the stage-1 val rows of A's sources
(B's extra val rows are dropped), so checkpoint selection uses identical images in both arms.

    uv run python tools/build_controlled_pretrain_csv.py
"""
import csv
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'experiments/controlled-data-pretraining/data')
OLD_GOLD = {'gold:' + k for k in ('kw2552_car_interior_segmentation', 'kw2604_car_interior_segmentation',
                                  'kw2610_car_interior_segmentation', 'kw2614_interior_segmentation',
                                  'kw2616_car_interior_segmentation')}
VIEWS = ('interior', 'interior_details', 'cubemap')
FIELDS = ['image_path', 'mask_path', 'dataset', 'view', 'split']


def in_a(r):
    return r['view'] != 'interior' or r['dataset'] in OLD_GOLD


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, 'data/interior_segmentation/pretraining.csv')))
            if r['view'] in VIEWS]
    arms = {
        'A': [r for r in rows if in_a(r)],
        'B': [r for r in rows if r['split'] == 'train' or in_a(r)],   # all train + A's val only
    }
    val_a = {r['image_path'] for r in arms['A'] if r['split'] == 'val'}
    val_b = {r['image_path'] for r in arms['B'] if r['split'] == 'val'}
    assert val_a == val_b, 'arms must share the same val set'
    os.makedirs(OUT, exist_ok=True)
    for name, sel in arms.items():
        path = os.path.join(OUT, 'pretrain_{}.csv'.format(name))
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
            w.writeheader()
            w.writerows(sel)
        c = Counter((r['view'], r['split']) for r in sel)
        print('{}: train {:6d} ({}) | val {} -> {}'.format(
            name, sum(v for (_, s), v in c.items() if s == 'train'),
            ', '.join('{} {}'.format(v, c[(v, 'train')]) for v in VIEWS),
            sum(v for (_, s), v in c.items() if s == 'val'), path))


if __name__ == '__main__':
    main()
