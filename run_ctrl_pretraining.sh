#!/bin/bash
# Controlled "more data" pretraining (experiments/controlled-data-pretraining), end to end:
# stage 1 A + B (heads, step-matched), stage 2 A + B (frozen encoder + 3 decoders), test eval, report.
cd /home/renato/projects/interior-segmentation/BiRefNet || exit 1
E=experiments/controlled-data-pretraining; mkdir -p $E/eval
VW=interior,interior_details,cubemap
log() { echo "[$(date '+%F %T')] $*"; }
for arm in A B; do
  log "===== stage 1: ctrl-pretrain-$arm ====="
  uv run python train.py --config configs/ctrl-pretrain-$arm.yaml > runs/ctrl-pretrain-$arm.console.log 2>&1 || { log "stage 1 $arm FAILED"; exit 1; }
  uv run python tools/merge_encoder_ckpt.py --encoder runs/ctrl-pretrain-$arm/best.pth \
      --rest runs/frozen-enc/enc-general.pth --out runs/frozen-enc/enc-ctrl-$arm.pth
done
for arm in A B; do
  log "===== stage 2: ctrl-finetune-$arm ====="
  uv run python train.py --config configs/ctrl-finetune-$arm.yaml > runs/ctrl-finetune-$arm.console.log 2>&1 || { log "stage 2 $arm FAILED"; exit 1; }
  uv run python tools/eval_views.py --checkpoint runs/ctrl-finetune-$arm/best.pth --mode decoders --views $VW \
      --val_csv data/interior_segmentation/finetuning.csv --split test --out $E/eval/test_$arm.csv
done
uv run python $E/report.py
log "===== done ====="
