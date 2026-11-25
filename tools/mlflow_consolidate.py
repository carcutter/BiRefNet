"""Copy MLflow runs from several per-run SQLite stores into ONE combined store, so they can be
compared side-by-side in a single MLflow UI. Copies params, tags, and full metric history
(preserving step + timestamp). Snapshot only — re-run to refresh a still-training run.

Per-epoch metrics (Val/*) are logged with step = epoch, but runs can have different epoch lengths,
so epoch curves don't line up. With --by_train_step (default on), every Val/* metric is ALSO copied as
`ValByStep/...` with step = epoch x steps_per_epoch (derived per run from its Train/loss history), so
curves can be compared at equal training progress.

Usage:
  uv run python tools/mlflow_consolidate.py \
      --source "heads (3-cat, general init)=pretrain-method-heads" \
      --source "broad heads (4 views, DIS-590)=broad-pretrain-heads" \
      --exp pretraining-heads-comparison --dest runs/mlflow_pretraining
  uv run mlflow ui --backend-store-uri sqlite:///$PWD/runs/mlflow_pretraining/mlflow.db --port 5000
With no --source it reproduces the original decoder-closeup comparison.
"""
import argparse
import os

import mlflow
from mlflow.entities import Metric
from mlflow.tracking import MlflowClient

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SOURCES = {                           # display label -> run dir under runs/
    'decoder-closeup (old data)':      'coarse-swin-l-decoder-closeup',
    'decoder-closeup (new data, bs8)': 'coarse-swin-l-decoder-closeup-newdata',
}


def log_batched(client, run_id, metrics, chunk=1000):
    for i in range(0, len(metrics), chunk):
        client.log_batch(run_id, metrics=metrics[i:i + chunk])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', action='append', metavar='LABEL=RUNDIR',
                    help='display label = run dir under runs/ (reads runs/<dir>/tb/mlflow.db). Repeatable.')
    ap.add_argument('--dest', default=os.path.join(BASE, 'runs', 'mlflow_combined'))
    ap.add_argument('--exp', default='decoder-closeup-comparison')
    ap.add_argument('--no_by_train_step', action='store_true', help='skip the ValByStep/* copies')
    args = ap.parse_args()
    sources = dict(s.split('=', 1) for s in args.source) if args.source else DEFAULT_SOURCES

    dest_dir = os.path.abspath(args.dest)
    dest_uri = 'sqlite:///' + os.path.join(dest_dir, 'mlflow.db')
    os.makedirs(dest_dir, exist_ok=True)
    mlflow.set_tracking_uri(dest_uri)
    dst = MlflowClient(tracking_uri=dest_uri)
    exp = dst.get_experiment_by_name(args.exp)
    exp_id = exp.experiment_id if exp else dst.create_experiment(args.exp)
    existing = {r.data.tags.get('source_run') for r in dst.search_runs([exp_id], max_results=1000)}

    for label, rundir in sources.items():
        src_db = os.path.join(BASE, 'runs', rundir, 'tb', 'mlflow.db')
        if not os.path.isfile(src_db):
            print('skip {} (no db at {})'.format(label, src_db)); continue
        if rundir in existing:
            print('skip {} (already in {}; delete the dest db to refresh)'.format(label, args.exp)); continue
        src = MlflowClient(tracking_uri='sqlite:///' + src_db)
        src_runs = []
        for e in src.search_experiments():
            src_runs += src.search_runs([e.experiment_id], max_results=1000)
        if not src_runs:
            print('skip {} (no runs)'.format(label)); continue
        r = src_runs[0]                        # one run per store in this project
        nid = dst.create_run(exp_id, run_name=label).info.run_id
        for k, v in r.data.params.items():
            dst.log_param(nid, k, v)
        for k, v in r.data.tags.items():
            if not k.startswith('mlflow.') or k in ('mlflow.note.content',):
                dst.set_tag(nid, k, v)
        dst.set_tag(nid, 'source_run', rundir)

        hist = {key: src.get_metric_history(r.info.run_id, key) for key in r.data.metrics}
        out = [Metric(m.key, m.value, m.timestamp, m.step) for ms in hist.values() for m in ms]
        if not args.no_by_train_step and 'Train/loss' in hist:
            train_steps = max(m.step for m in hist['Train/loss']) + 1
            val = [m for k, ms in hist.items() if k.startswith('Val/') for m in ms]
            n_epochs = max((m.step for m in val), default=0)
            if n_epochs:
                spe = round(train_steps / n_epochs)
                out += [Metric('ValByStep/' + m.key[4:], m.value, m.timestamp, m.step * spe) for m in val]
                dst.set_tag(nid, 'steps_per_epoch', str(spe))
                print('  {}: {} train steps / {} epochs -> {} steps/epoch'.format(label, train_steps, n_epochs, spe))
        log_batched(dst, nid, out)
        dst.set_terminated(nid, status='FINISHED' if r.info.status == 'FINISHED' else r.info.status)
        print('copied {:40s} -> run {}  ({} metrics, {} points)'.format(label, nid[:8], len(hist), len(out)))

    print('\ncombined store: {}'.format(dest_uri))
    print('serve: uv run mlflow ui --backend-store-uri {} --port 5000'.format(dest_uri))


if __name__ == '__main__':
    main()
