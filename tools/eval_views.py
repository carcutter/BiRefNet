#!/usr/bin/env python3
"""Per-image, per-view evaluation of a (multi-decoder / multi-head) BiRefNet checkpoint.

Runs the checkpoint over a val CSV with the SAME preprocessing and metric as train.py's validate()
(MyData val path, fp16 autocast, metrics._binary_metrics) and routes each image to its view's
head/decoder. Writes one row per image so two models can be compared PAIRED (same images).

    uv run python tools/eval_views.py --checkpoint runs/frozen-enc-heads/best.pth \
        --mode decoders --views interior,interior_details,cubemap \
        --val_csv experiments/pretrain-methods/data/pretrain_method_3cat_test.csv --out per_image.csv

The architecture env vars (BIREFNET_BB / BIREFNET_MD_*) must be set before config/model import,
so this script sets them from its args first — one model per process.
"""
import argparse
import csv
import os
import sys


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--mode', default='single', choices=['single', 'heads', 'decoders'])
    ap.add_argument('--views', default='', help='ordered view list (head/decoder index = position)')
    ap.add_argument('--val_csv', required=True)
    ap.add_argument('--split', default=None,
                    help="keep only rows whose `split` column equals this (e.g. 'test' for finetuning.csv)")
    ap.add_argument('--bb', default='swin_v1_l')
    ap.add_argument('--contour_radius', type=int, default=4)
    ap.add_argument('--out', required=True)
    return ap.parse_args()


def main():
    args = parse()
    os.environ['BIREFNET_BB'] = args.bb
    os.environ['BIREFNET_MD_MODE'] = args.mode
    os.environ['BIREFNET_MD_VIEWS'] = args.views if args.mode != 'single' else ''
    sys.argv = sys.argv[:1]          # keep train-side arg parsers (if any get imported) quiet
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    os.chdir(root)

    import torch
    from config import Config
    from dataset import MyData
    from metrics import _binary_metrics
    from models.birefnet import BiRefNet
    from utils import check_state_dict

    cfg = Config()
    views = [v for v in args.views.split(',') if v]
    v2i = {v: i for i, v in enumerate(views)}

    model = BiRefNet(bb_pretrained=False)
    sd = check_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    model.load_state_dict(sd, strict=True)
    model = model.cuda().eval()

    ds = MyData(datasets=None, data_size=cfg.size, is_train=False, csv_path=args.val_csv,
                csv_image_root=cfg.csv_image_root, split_value=args.split)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=8, pin_memory=True)

    rows = []
    with torch.no_grad():
        for img, gt, lp in loader:
            lp = lp[0]
            view = ds.label_to_domain[lp]
            vid = None if args.mode == 'single' else torch.tensor([v2i[view]], device='cuda')
            with torch.amp.autocast('cuda', dtype=torch.float16):
                pred = model(img.cuda(non_blocking=True), view_ids=vid)
            pred = (pred[-1] if isinstance(pred, (list, tuple)) else pred).float().sigmoid().cpu()
            m = _binary_metrics(pred, gt.float(), contour_radius=args.contour_radius)
            rows.append({'label_path': lp, 'view': view, **m})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['label_path', 'view', 'contour_miou', 'iou', 'f1', 'mae'])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    by = {}
    for r in rows:
        by.setdefault(r['view'], []).append(r['contour_miou'])
    per = {v: sum(x) / len(x) for v, x in by.items()}
    print('{}: n={} macro={:.4f} | {}'.format(args.checkpoint, len(rows), sum(per.values()) / len(per),
          ' '.join('{}={:.4f}'.format(v, per[v]) for v in sorted(per))))


if __name__ == '__main__':
    main()
