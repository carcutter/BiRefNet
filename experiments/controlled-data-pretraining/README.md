# Controlled "more data" encoder pretraining

## Question

With everything else held identical, does pretraining the heads encoder on **more interior data**
(+3 gold folders and equirect panoramas: 17,601 vs 12,131 training images) give a better frozen
encoder for the 3 per-view decoders?

## Context

[`../broad-pretraining/`](../broad-pretraining/README.md) compared the old heads encoder with a
"broad" one and found the broad one no better — but the two differed in **four** ways at once (data,
init: general vs DIS-590, the aspect + jpeg augs, a 4th exterior head) and the old encoder had
trained on half the test set, so only a small "clean" subset was fair and cubemap couldn't be
compared. This experiment re-runs both from scratch under identical conditions, changing only the data.

## Method

**Stage 1 (encoder pretraining, heads mode)** — `configs/ctrl-pretrain-{A,B}.yaml`:

| | A — old data sources | B — more data |
|---|---|---|
| interior | 6,313 (gold kw2552, kw2604, kw2610, kw2614, kw2616 — the folders the old encoder used) | 11,783 (+ kw2618, kw2622, kw2626, 135 equirect panoramas) |
| interior_details | 5,008 | 5,008 (same images) |
| cubemap | 810 | 810 (same images) |
| **train** | **12,131** | **17,601** |
| val (checkpoint selection) | 633 | the **same** 633 |
| epochs × steps/epoch | 49 × 6,065 ≈ 297k steps | 34 × 8,800 ≈ 299k steps |

Identical in both: init **stock general** BiRefNet Swin-L (`runs/frozen-enc/enc-general.pth`),
**3 heads** (interior / interior_details / cubemap; exterior left out), augs = default **+ jpeg only**
(p 0.5, q 70–95; no aspect), bs 2, 1024², fp16, balanced per-view sampling, macro selection,
relaxed-loss phase = second half of training, **no early stopping** (keeps the step budgets matched).
Data: `data/pretrain_{A,B}.csv`, carved from `data/interior_segmentation/pretraining.csv` by
`tools/build_controlled_pretrain_csv.py`, so **neither arm ever sees the test split**.

**Stage 2** — `configs/ctrl-finetune-{A,B}.yaml`: each encoder FROZEN under 3 per-view decoders, both
starting from the stock general decoder (cloned ×3), same data for both
(`data/interior_segmentation/finetuning.csv`: train 17,601 / val 926 / test 3,644), same augs (default +
jpeg), bs 8, view-homogeneous balanced batches, ≤30 ep, patience 6.

**Evaluation**: both stage-2 `best.pth` on the **full test split** (3,644 images, unseen by both
encoders — no clean-subset workaround needed; cubemap = 216 faces / 36 panoramas), paired per image
with 95% bootstrap CIs (`report.py` → `results_test.csv`).

**Caveat:** one seed per arm. Note B's stage-2 decoders and A's both train on the same 17,601 images —
so A's decoders do see the extra gold folders; only the *encoder* pretraining differs.

```bash
uv run python tools/build_controlled_pretrain_csv.py
bash run_ctrl_pretraining.sh      # stage 1 A, B -> stage 2 A, B -> test eval -> report (~7 days, one L40S)
```

## Findings

_Launched 2026-12-07._

## Result artifact

`results_test.csv` + per-image `eval/test_{A,B}.csv` (written by the runner); checkpoints
`runs/ctrl-pretrain-{A,B}/best.pth`, `runs/ctrl-finetune-{A,B}/best.pth` (gitignored).
