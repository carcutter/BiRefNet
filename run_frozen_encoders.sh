#!/bin/bash
# Frozen-encoder comparison: 4 arms SEQUENTIALLY (one GPU), then summarize.
# See experiments/frozen-encoder-three-decoders/README.md.
cd /home/renato/projects/interior-segmentation/BiRefNet || exit 1
G=weights/BiRefNet-general-resolution_512x512-fp16-epoch_216.pth
mkdir -p runs/frozen-enc
for e in general baseline heads decoders; do      # (re)build the merged init ckpts if missing
  src=$G; [ "$e" != general ] && src=runs/pretrain-method-$e/best.pth
  [ -f runs/frozen-enc/enc-$e.pth ] || uv run python tools/merge_encoder_ckpt.py --encoder "$src" --rest "$G" --out runs/frozen-enc/enc-$e.pth
done
for e in general baseline heads decoders; do
  echo "[$(date '+%F %T')] ===== frozen-enc-$e ====="
  uv run python train.py --config configs/frozen-enc-$e.yaml > runs/frozen-enc-$e.console.log 2>&1
  echo "[$(date '+%F %T')] ===== frozen-enc-$e finished (exit $?) ====="
  uv run python experiments/frozen-encoder-three-decoders/summarize.py
done
