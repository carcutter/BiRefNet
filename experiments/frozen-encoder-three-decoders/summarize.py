#!/usr/bin/env python3
"""Summarize the frozen-encoder arms from their console logs -> results.csv (+ print a table).
Per arm: best macro Contour_mIoU (the selection metric), its epoch, and the per-view values at that
epoch. Re-runnable at any time (partial runs report their best-so-far)."""
import csv, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARMS = ['general', 'baseline', 'heads', 'decoders']
VIEWS = ['interior', 'interior_details', 'cubemap']
rows = []
for a in ARMS:
    log = os.path.join(ROOT, 'runs', 'frozen-enc-{}.console.log'.format(a))
    if not os.path.isfile(log):
        continue
    txt = open(log, errors='replace').read()
    pv = {int(m.group(1)): m.group(2) for m in re.finditer(r'Val @ epoch (\d+) per-view Contour_mIoU: (.*)', txt)}
    if not pv:
        continue
    def macro(s): return float(re.search(r'macro=([0-9.]+)', s).group(1))
    ep = max(pv, key=lambda e: macro(pv[e]))
    r = {'encoder': a, 'best_epoch': ep, 'epochs_run': max(pv), 'macro': macro(pv[ep]),
         'done': 'Training done' in txt}
    for v in VIEWS:
        m = re.search(r'\b{}=([0-9.]+)'.format(v), pv[ep])
        r[v] = float(m.group(1)) if m else None
    rows.append(r)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results.csv')
cols = ['encoder', 'macro'] + VIEWS + ['best_epoch', 'epochs_run', 'done']
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
print('| encoder | macro | ' + ' | '.join(VIEWS) + ' | best ep | epochs | done |')
print('|---' * (len(cols)) + '|')
for r in sorted(rows, key=lambda r: -r['macro']):
    print('| {} | {:.4f} | {} | {} | {} | {} |'.format(r['encoder'], r['macro'],
          ' | '.join('{:.4f}'.format(r[v]) for v in VIEWS), r['best_epoch'], r['epochs_run'], r['done']))
print('-> ' + out, file=sys.stderr)
