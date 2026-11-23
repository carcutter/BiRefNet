#!/usr/bin/env python3
"""Build the BROAD pretraining set (stage 1 on more data) with an explicit view + split column.

Views and sources (train/test split taken from each source's own split CSVs — never re-split):
  interior          data/interior_segmentation/index.csv (all 8 gold folders, kw2622 dupes of
                    kw2618 removed) + interior_360 EQUIRECTANGULAR panoramas (not_backgrounded)
  interior_details  details/{old_dataset, kw2628_interior_segmentation_closeups,
                    kw2624_interior_segmentation_refinement}
  exterior_details  details/cropped_exterior_images (wheel/rim crops)
  cubemap           interior_360 cube faces (processed/interior_360_notbg_cube)
Left out on purpose: details/exterior_originals; exterior_details/ (no masks).

360 rule: a panorama's equirect image and its 6 cube faces always land on the SAME side of the
split — the pano-level split of processed/interior_360_cube/{train,test}.csv — so no panorama is
seen in training through one representation and tested through the other.

    uv run python tools/build_broad_pretrain_csv.py            # writes experiments/broad-pretraining/data/

Also writes data/interior_segmentation/pretraining.csv: the STAGE-1 (encoder pretraining) set = every
row of the train split, with `split` re-marked as stage-1 `train` or `val`. The val slice (default 5%
per view, seed 42) is only for picking the stage-1 checkpoint; 360 rows are held out by PANORAMA
(an equirect and its 6 cube faces stay together). The source test split is never in this file.
"""
import argparse
import csv
import glob
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DL = os.path.join(ROOT, 'data_link')
FIELDS = ['image_path', 'mask_path', 'dataset', 'view', 'split']
DETAILS = [('old_dataset', 'interior_details'),
           ('kw2628_interior_segmentation_closeups', 'interior_details'),
           ('kw2624_interior_segmentation_refinement', 'interior_details'),
           ('cropped_exterior_images', 'exterior_details')]


def _stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def _pano_side():
    side = {}
    for s in ('train', 'test'):
        for r in csv.DictReader(open(os.path.join(DL, 'processed/interior_360_cube', s + '.csv'))):
            side[os.path.basename(r['image_path']).split('__cubemap')[0]] = s
    return side


def collect():
    rows = []
    # interior: gold index (already deduped, carries its split)
    for r in csv.DictReader(open(os.path.join(ROOT, 'data/interior_segmentation/index.csv'))):
        rows.append(dict(image_path=r['image_path'], mask_path=r['mask_path'], dataset='gold:' + r['dataset'],
                         view='interior', split=r['split']))
    side = _pano_side()
    # interior: equirectangular panoramas, split follows their cube faces
    for ip in sorted(glob.glob(os.path.join(DL, 'interior_360/not_backgrounded/*'))):
        st = _stem(ip)
        rows.append(dict(image_path=os.path.realpath(ip),
                         mask_path=os.path.realpath(os.path.join(DL, 'interior_360/masks', st + '.png')),
                         dataset='interior_360_equirect', view='interior', split=side[st]))
    # details
    for d, view in DETAILS:
        for s in ('train', 'test'):
            for r in csv.DictReader(open(os.path.join(DL, 'details', d, s + '.csv'))):
                rows.append(dict(image_path=r['image_path'].strip(), mask_path=r['mask_path'].strip(),
                                 dataset='details/' + d, view=view, split=s))
    # cubemap faces (not-backgrounded images + projected masks), pano-level split
    cube = os.path.join(DL, 'processed/interior_360_notbg_cube')
    for s in ('train', 'test'):
        for r in csv.DictReader(open(os.path.join(DL, 'processed/interior_360_cube', s + '.csv'))):
            st = _stem(r['image_path'])
            rows.append(dict(image_path=os.path.realpath(os.path.join(cube, 'images', st + '.jpg')),
                             mask_path=os.path.realpath(os.path.join(cube, 'masks', st + '.png')),
                             dataset='interior_360_cube', view='cubemap', split=s))
    return rows


def check(rows):
    missing = [r for r in rows if not (os.path.isfile(r['image_path']) and os.path.isfile(r['mask_path']))]
    if missing:
        raise SystemExit('{} rows missing on disk, e.g. {}'.format(len(missing), missing[0]))
    dup = len(rows) - len({r['image_path'] for r in rows})
    if dup:
        raise SystemExit('{} duplicate image paths'.format(dup))
    # pano leakage: any panorama id on both sides (equirect or any face)
    pano = {}
    for r in rows:
        if r['dataset'].startswith('interior_360'):
            pano.setdefault(_stem(r['image_path']).split('__cubemap')[0], set()).add(r['split'])
    leak = [p for p, s in pano.items() if len(s) > 1]
    if leak:
        raise SystemExit('{} panoramas on both sides of the split'.format(len(leak)))
    tr = {_stem(r['image_path']) for r in rows if r['split'] == 'train'}
    te = {_stem(r['image_path']) for r in rows if r['split'] == 'test'}
    if tr & te:
        raise SystemExit('{} filename stems in both train and test'.format(len(tr & te)))


def stage1_rows(rows, val_frac, seed):
    """Train-split rows only, re-marked stage-1 train/val. Holdout per view; 360 grouped by pano."""
    import random
    rng = random.Random(seed)
    train = [dict(r) for r in rows if r['split'] == 'train']
    group = lambda r: (r['view'], _stem(r['image_path']).split('__cubemap')[0]
                       if r['dataset'].startswith('interior_360') else r['image_path'])
    by_view = {}
    for r in train:
        by_view.setdefault(r['view'], set()).add(group(r)[1])
    # panoramas appear in two views (equirect -> interior, faces -> cubemap): hold them out jointly
    panos = sorted({_stem(r['image_path']).split('__cubemap')[0] for r in train
                    if r['dataset'].startswith('interior_360')})
    val_panos = set(rng.sample(panos, max(1, round(len(panos) * val_frac))))
    val_keys = set()
    for v in sorted(by_view):
        keys = sorted(k for k in by_view[v] if k not in set(panos))
        val_keys.update(rng.sample(keys, round(len(keys) * val_frac)))
    for r in train:
        k = group(r)[1]
        r['split'] = 'val' if (k in val_panos or k in val_keys) else 'train'
    return train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out_dir', default=os.path.join(ROOT, 'experiments/broad-pretraining/data'))
    ap.add_argument('--pretraining_csv', default=os.path.join(ROOT, 'data/interior_segmentation/pretraining.csv'))
    ap.add_argument('--stage1_val', type=float, default=0.05, help='stage-1 val fraction per view (checkpoint selection)')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    rows = collect()
    check(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    for name, sel in [('broad_pretrain.csv', rows), ('broad_pretrain_train.csv', [r for r in rows if r['split'] == 'train']),
                      ('broad_pretrain_test.csv', [r for r in rows if r['split'] == 'test'])]:
        with open(os.path.join(args.out_dir, name), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(sel)
    c = Counter((r['view'], r['dataset'].split(':')[0] if r['dataset'].startswith('gold') else r['dataset'], r['split'])
                for r in rows)
    print('{:17s} {:48s} {:>6s} {:>5s}'.format('view', 'source', 'train', 'test'))
    for v, d in sorted({(k[0], k[1]) for k in c}):
        print('{:17s} {:48s} {:6d} {:5d}'.format(v, d, c[(v, d, 'train')], c[(v, d, 'test')]))
    vc = Counter((r['view'], r['split']) for r in rows)
    print('\n{:17s} {:>6s} {:>5s} {:>6s}'.format('view', 'train', 'test', 'total'))
    for v in ('interior', 'interior_details', 'exterior_details', 'cubemap'):
        print('{:17s} {:6d} {:5d} {:6d}'.format(v, vc[(v, 'train')], vc[(v, 'test')], vc[(v, 'train')] + vc[(v, 'test')]))
    t = Counter(r['split'] for r in rows)
    print('{:17s} {:6d} {:5d} {:6d}'.format('TOTAL', t['train'], t['test'], len(rows)))
    print('checks passed: all on disk, no duplicate paths, no panorama/stem on both sides of the split')
    print('-> ' + args.out_dir)

    st1 = stage1_rows(rows, args.stage1_val, args.seed)
    test_stems = {_stem(r['image_path']) for r in rows if r['split'] == 'test'}
    assert not test_stems & {_stem(r['image_path']) for r in st1}, 'test rows leaked into pretraining.csv'
    pano_side = {}
    for r in st1:
        if r['dataset'].startswith('interior_360'):
            pano_side.setdefault(_stem(r['image_path']).split('__cubemap')[0], set()).add(r['split'])
    assert all(len(v) == 1 for v in pano_side.values()), 'a panorama is split across stage-1 train/val'
    with open(args.pretraining_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(st1)
    sc = Counter((r['view'], r['split']) for r in st1)
    print('\nSTAGE-1 pretraining.csv (train split only; split = stage-1 train/val):')
    print('{:17s} {:>6s} {:>5s} {:>6s}'.format('view', 'train', 'val', 'total'))
    for v in ('interior', 'interior_details', 'exterior_details', 'cubemap'):
        print('{:17s} {:6d} {:5d} {:6d}'.format(v, sc[(v, 'train')], sc[(v, 'val')], sc[(v, 'train')] + sc[(v, 'val')]))
    t1 = Counter(r['split'] for r in st1)
    print('{:17s} {:6d} {:5d} {:6d}'.format('TOTAL', t1['train'], t1['val'], len(st1)))
    eq = Counter(r['split'] for r in st1 if r['dataset'] == 'interior_360_equirect')
    print('  (equirect panoramas: {} train / {} val; their cube faces on the same side)'.format(eq['train'], eq['val']))
    print('-> ' + args.pretraining_csv)


if __name__ == '__main__':
    main()
