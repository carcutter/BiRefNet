#!/usr/bin/env python3
"""Paired per-image comparison of the two stage-2 models on the full test split (3,644 images, unseen by
both encoders): A = old-data encoder, B = more-data encoder. Writes results_test.csv here."""
import csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'frozen-encoder-three-decoders'))
from compare_paired import main as paired  # noqa: E402
res = paired(os.path.join(HERE, 'eval', 'test_A.csv'), os.path.join(HERE, 'eval', 'test_B.csv'))
with open(os.path.join(HERE, 'results_test.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
print('== TEST split (A = old data, B = more data) ==')
print('{:17s} {:>5s} {:>8s} {:>8s} {:>8s}  {:>20s} {:>7s}'.format('view', 'n', 'A', 'B', 'B-A', '95% CI', 'B wins'))
for r in res:
    if r['metric'] == 'contour_miou':
        print('{:17s} {:5d} {:8.4f} {:8.4f} {:+8.4f}  [{:+.4f}, {:+.4f}] {:6.0%}'.format(
            r['view'], r['n'], r['A'], r['B'], r['diff_B_minus_A'], r['ci95_lo'], r['ci95_hi'], r['B_wins_frac']))
