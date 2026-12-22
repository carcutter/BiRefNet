#!/usr/bin/env python3
"""Stage-2 report: old vs new frozen encoder (each + 3 per-view decoders) on the untouched test split.

Joins the per-image results of tools/eval_views.py with finetuning.csv's `old_encoder_seen` flag and
runs the paired bootstrap comparison (../frozen-encoder-three-decoders/compare_paired.py) twice:
on the FULL test split and on the CLEAN subset (old_encoder_seen=no — unseen by both encoders).
Writes results_full.csv / results_clean.csv here. A = old heads encoder, B = new broad encoder.
Optional argv[1] picks another B arm (eval/test_<arm>.csv), e.g. `broadcont`; its outputs get a
`_<arm>` suffix so the original broad results are kept.
"""
import csv, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'experiments/frozen-encoder-three-decoders'))
from compare_paired import main as paired  # noqa: E402

flag = {}
for r in csv.DictReader(open(os.path.join(ROOT, 'data/interior_segmentation/finetuning.csv'))):
    if r['split'] == 'test':
        flag[os.path.realpath(r['mask_path'])] = r['old_encoder_seen']
ARM = sys.argv[1] if len(sys.argv) > 1 else 'broad'
SUFFIX = '' if ARM == 'broad' else '_' + ARM
A, B = (os.path.join(HERE, 'eval', f) for f in ('test_oldheads.csv', 'test_{}.csv'.format(ARM)))
for name, keep in (('full', lambda f: True), ('clean', lambda f: f == 'no')):
    tmp = []
    for src in (A, B):
        rows = [r for r in csv.DictReader(open(src)) if keep(flag[os.path.realpath(r['label_path'])])]
        t = tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, newline='')
        w = csv.DictWriter(t, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); t.close()
        tmp.append(t.name)
    res = paired(*tmp)
    out = os.path.join(HERE, 'results_{}{}.csv'.format(name, SUFFIX))
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    print('\n== {} test (A = old heads encoder, B = {}) =='.format(name.upper(), ARM))
    print('{:17s} {:>5s} {:>8s} {:>8s} {:>8s}  {:>20s} {:>7s}'.format('view', 'n', 'A', 'B', 'B-A', '95% CI', 'B wins'))
    for r in res:
        if r['metric'] == 'contour_miou':
            print('{:17s} {:5d} {:8.4f} {:8.4f} {:+8.4f}  [{:+.4f}, {:+.4f}] {:6.0%}'.format(
                r['view'], r['n'], r['A'], r['B'], r['diff_B_minus_A'], r['ci95_lo'], r['ci95_hi'], r['B_wins_frac']))
    for t in tmp: os.unlink(t)
