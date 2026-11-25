#!/bin/bash
# Stage 2 of experiments/broad-pretraining: train both arms sequentially, score both on the
# untouched test split, write the paired comparison (full + clean test).
cd /home/renato/projects/interior-segmentation/BiRefNet || exit 1
E=experiments/broad-pretraining; mkdir -p $E/eval
VW=interior,interior_details,cubemap
for arm in broad oldheads; do
  echo "[$(date '+%F %T')] ===== finetune3dec-$arm ====="
  uv run python train.py --config configs/finetune3dec-$arm.yaml > runs/finetune3dec-$arm.console.log 2>&1
  echo "[$(date '+%F %T')] ===== finetune3dec-$arm finished (exit $?) ====="
done
for arm in broad oldheads; do
  uv run python tools/eval_views.py --checkpoint runs/finetune3dec-$arm/best.pth --mode decoders --views $VW \
      --val_csv data/interior_segmentation/finetuning.csv --split test --out $E/eval/test_$arm.csv
done
uv run python $E/stage2_report.py
echo "[$(date '+%F %T')] ===== stage 2 done ====="
