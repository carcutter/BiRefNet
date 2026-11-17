#!/usr/bin/env python3
"""Paired per-image comparison of two eval_views.py outputs (same val images).

For each view (and macro): mean of A, mean of B, mean paired difference B-A with a 95% bootstrap CI
(resampling images; macro resamples within each view), and the fraction of images where B beats A.
A difference whose CI excludes 0 is not explained by which images happen to be in the val set (it
says nothing about seed-to-seed training variance, which needs repeated runs).

    python compare_paired.py eval/heads_pretrain_end2end.csv eval/frozen_heads_3dec.csv
"""
import csv
import sys

import numpy as np

METRICS = ['contour_miou', 'iou', 'f1', 'mae']


def load(p):
    with open(p) as f:
        return {r['label_path']: r for r in csv.DictReader(f)}


def main(a_path, b_path, n_boot=10000, seed=0):
    A, B = load(a_path), load(b_path)
    keys = sorted(set(A) & set(B))
    assert len(keys) == len(A) == len(B), 'the two evals must cover the same images'
    views = sorted({A[k]['view'] for k in keys})
    rng = np.random.default_rng(seed)
    out = []
    for metric in METRICS:
        per = {}
        for v in views:
            ks = [k for k in keys if A[k]['view'] == v]
            a = np.array([float(A[k][metric]) for k in ks]); b = np.array([float(B[k][metric]) for k in ks])
            per[v] = (a, b)
        boots = {v: per[v][1][idx] - per[v][0][idx] for v in views
                 for idx in [rng.integers(0, len(per[v][0]), (n_boot, len(per[v][0])))]}
        for v in views + ['macro']:
            if v == 'macro':
                ma = np.mean([per[x][0].mean() for x in views]); mb = np.mean([per[x][1].mean() for x in views])
                bd = np.mean([boots[x].mean(1) for x in views], axis=0)
                win = np.mean([np.mean(per[x][1] > per[x][0]) for x in views])
                n = sum(len(per[x][0]) for x in views)
            else:
                a, b = per[v]; ma, mb = a.mean(), b.mean(); bd = boots[v].mean(1)
                win = np.mean(b > a); n = len(a)
            lo, hi = np.percentile(bd, [2.5, 97.5])
            out.append({'metric': metric, 'view': v, 'n': n, 'A': ma, 'B': mb, 'diff_B_minus_A': mb - ma,
                        'ci95_lo': lo, 'ci95_hi': hi, 'B_wins_frac': win})
    return out


if __name__ == '__main__':
    rows = main(sys.argv[1], sys.argv[2])
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
