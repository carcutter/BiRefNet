#!/usr/bin/env python3
"""Assemble a multi-domain (multi-view) training CSV from several per-view sources.

Each source is an existing CSV (interior / exterior / details / 360 ...). This merges them into
one index CSV that carries an explicit ``view`` column, which the training loader (dataset.py)
reads to know each row's domain — enabling per-view balanced sampling, stratified splitting and
per-view metrics (all opt-in via config/CLI; see docs/MULTIDOMAIN.md).

Usage
-----
    # merge, tagging every row of each source with a fixed view
    python tools/build_multidomain_csv.py \
        --source interior=data/interior_segmentation/index.csv \
        --source exterior=data/interior_segmentation/exterior.csv \
        --source interior_details=data/interior_segmentation/details_closeup.csv \
        --out data/interior_segmentation/multidomain.csv

    # 'auto' derives each row's view from its `dataset` column (view_mapping.canonical_view)
    python tools/build_multidomain_csv.py \
        --source auto=data/interior_segmentation/ftrim_gold_plus_exterior.csv \
        --out data/interior_segmentation/multidomain.csv

    # also emit a STRATIFIED per-view train/val split (same scheme as dataset.py stratify_split)
    python tools/build_multidomain_csv.py --source ... --out .../multidomain.csv --split 0.2 --seed 42

The merged CSV preserves every input column (union of headers) and adds/overwrites ``view``.
Columns the loader understands: image_path/mask_path (or image/mask), wheel_boxes, crop_box, view.
"""
import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from view_mapping import canonical_view, VIEWS, DEFAULT_VIEW   # noqa: E402


def _read_rows(path):
    with open(path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        return [dict(r) for r in reader], list(reader.fieldnames or [])


def _assign_view(row, view):
    if view == 'auto':
        img = (row.get('image_path') or row.get('image') or '')
        return canonical_view(raw=(row.get('dataset') or ''), image_path=img, default=DEFAULT_VIEW)
    return view


def _stratified_split(rows, val_frac, seed):
    """Hold out val_frac WITHIN each view — identical scheme to dataset.py's stratify_split
    (per-view rng seeded seed+view_index over sorted view names), so a builder-made split and a
    load-time split agree."""
    by_view = defaultdict(list)
    for i, r in enumerate(rows):
        by_view[r['view']].append(i)
    val_idx = set()
    for vi, view in enumerate(sorted(by_view)):
        members = np.array(by_view[view])
        rng = np.random.default_rng(seed + vi)
        rng.shuffle(members)
        n_val = int(round(len(members) * val_frac))
        val_idx.update(members[:n_val].tolist())
    train = [r for i, r in enumerate(rows) if i not in val_idx]
    val = [r for i, r in enumerate(rows) if i in val_idx]
    return train, val


def _write(path, rows, fieldnames):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', action='append', required=True, metavar='VIEW=CSV',
                    help='view=path. VIEW is a canonical view ({}) or "auto" to derive per row '
                         'from the dataset column. Repeatable.'.format('/'.join(VIEWS)))
    ap.add_argument('--out', required=True, help='Output merged CSV path.')
    ap.add_argument('--split', type=float, default=0.0,
                    help='If >0, also write <out>_train.csv / <out>_test.csv with this val fraction, '
                         'stratified per view.')
    ap.add_argument('--seed', type=int, default=42, help='RNG seed for the stratified split.')
    args = ap.parse_args()

    all_rows, all_fields = [], []
    for spec in args.source:
        if '=' not in spec:
            raise SystemExit('--source must be VIEW=CSV, got: {}'.format(spec))
        view, path = spec.split('=', 1)
        view = view.strip()
        if view != 'auto' and view not in VIEWS:
            print('[warn] view "{}" is not in the canonical set {} (allowed, just unusual).'.format(view, VIEWS))
        if not os.path.isfile(path):
            raise SystemExit('source CSV not found: {}'.format(path))
        rows, fields = _read_rows(path)
        for r in rows:
            r['view'] = _assign_view(r, view)
        for fld in fields:
            if fld not in all_fields:
                all_fields.append(fld)
        all_rows.extend(rows)
        print('  {:>16s}  {:5d} rows  <- {}'.format(view, len(rows), path))

    if 'view' not in all_fields:
        all_fields.append('view')

    _write(args.out, all_rows, all_fields)
    counts = Counter(r['view'] for r in all_rows)
    print('\nWrote {} ({} rows). Views: {}'.format(
        args.out, len(all_rows), ', '.join('{}={}'.format(k, v) for k, v in sorted(counts.items()))))

    if args.split and 0.0 < args.split < 1.0:
        train, val = _stratified_split(all_rows, args.split, args.seed)
        base, ext = os.path.splitext(args.out)
        tr_path, va_path = base + '_train' + ext, base + '_test' + ext
        _write(tr_path, train, all_fields)
        _write(va_path, val, all_fields)
        tc, vc = Counter(r['view'] for r in train), Counter(r['view'] for r in val)
        print('Stratified split (val={}, seed={}):'.format(args.split, args.seed))
        print('  train {:5d}  {}'.format(len(train), dict(sorted(tc.items()))))
        print('  val   {:5d}  {}'.format(len(val), dict(sorted(vc.items()))))
        print('  -> {}\n  -> {}'.format(tr_path, va_path))


if __name__ == '__main__':
    main()
