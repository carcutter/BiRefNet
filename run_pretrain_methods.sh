#!/bin/bash
# Run the three pretraining-method experiments SEQUENTIALLY (one GPU) and summarize.
# baseline (1 decoder) -> heads (3x 1x1 output heads) -> decoders (3 full decoders).
# All share data/split/init/batch size; only the decoder architecture differs. See
# docs/PRETRAIN_METHODS.md. Each uses early stopping; best.pth is selected on macro Contour_mIoU.
cd /home/renato/projects/interior-segmentation/BiRefNet || exit 1
RES=runs/pretrain_methods_results.txt
mkdir -p runs
{ echo "=== pretraining-method comparison ==="; echo "started: $(date '+%F %T')"; echo; } > "$RES"

for cfg in baseline heads decoders; do
  echo "[$(date '+%F %T')] ===== launching pretrain-method-$cfg ====="
  uv run python3 train.py --config "configs/pretrain-method-$cfg.yaml" \
    > "runs/pretrain-method-$cfg.console.log" 2>&1
  code=$?
  log="runs/pretrain-method-$cfg/log.txt"
  done_line=$(grep -i "Training done" "$log" 2>/dev/null | tail -1)
  # last per-view val line = per-view breakdown near the end of training
  pv=$(grep -i "per-view Contour_mIoU" "$log" 2>/dev/null | tail -1)
  {
    echo "--- $cfg (exit $code) ---"
    echo "  $done_line"
    echo "  $pv"
    echo
  } >> "$RES"
  echo "[$(date '+%F %T')] ===== $cfg finished (exit $code) ====="
done

echo "finished: $(date '+%F %T')" >> "$RES"
echo
echo "================= SUMMARY ================="
cat "$RES"
