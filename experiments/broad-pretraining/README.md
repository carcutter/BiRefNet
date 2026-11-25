# Broad encoder pretraining (heads mode on more data)

## Question

Does stage-1 encoder pretraining on a **broader, larger** set — all 8 gold interior folders, all
details, exterior wheel/rim crops, cubemap faces and equirect panoramas, with aspect-ratio and JPEG
augmentations — give a better shared encoder than the heads encoder pretrained only on the
3-category set (interior / interior_details / cubemap, 13,280 images)?

## Context

Stage 1 ([`docs/PRETRAIN_METHODS.md`](../../docs/PRETRAIN_METHODS.md)) picked **heads** as the best
pretraining method; stage 2 ([`../frozen-encoder-three-decoders/`](../frozen-encoder-three-decoders/README.md))
confirmed its encoder is the best frozen backbone (0.8445 macro) and that multi-domain pretraining
beats the stock encoder by ~0.04. But both stages trained on the **same** 13,280 images and used the
same val set, so the stage-1 encoder had already fit the stage-2 data. This experiment pretrains on a
superset with a clean held-out test split, which is the usual meaning of "pretraining".

## Method

**Stage 1 (this run): `configs/broad-pretrain-heads.yaml`** — the winning heads recipe, changed only in:
- **Data:** `data/interior_segmentation/pretraining.csv` (built by `tools/build_broad_pretrain_csv.py`):
  the train split of every source; `split` marks stage-1 train / val (val only picks the checkpoint).

  | view (head) | sources | stage-1 train | stage-1 val |
  |---|---|---|---|
  | interior | gold, 8 folders (kw2622 dupes of kw2618 removed) + equirect panoramas 135/7 | 11,783 | 620 |
  | interior_details | details/old_dataset, kw2628 closeups, kw2624 refinement | 5,008 | 264 |
  | exterior_details | details/cropped_exterior_images (wheel/rim crops) | 1,067 | 56 |
  | cubemap | interior_360 cube faces (not-backgrounded) | 810 | 42 |
  | **total** | | **18,668** | **982** |

  Left out: `details/exterior_originals` (by choice), `exterior_details/` (no masks). 360 is split by
  panorama everywhere (an equirect and its 6 faces share a side). The sources' **test** splits (3,925
  images: `experiments/broad-pretraining/data/broad_pretrain_test.csv`) are never used in stage 1.
- **4 heads** (interior / interior_details / exterior_details / cubemap) instead of 3.
- **Augmentations:** default set + `aspect` (p 0.3, crop ratio 0.5–2.0) + `jpeg` (p 0.5, q 70–95).
- **Schedule:** 28 epochs × 9,334 steps = 261k steps ≈ the previous run's 266k (step-matched, so
  "more data" isn't confounded with "more training"); relaxed-loss phase = last 14 epochs (same
  half-and-half shape as before). bs 2, 1024², fp16, balanced per-view sampling, macro selection,
  early stop patience 8.
- **Init:** the public DIS-pretrained BiRefNet Swin-L, `weights/BiRefNet-DIS-epoch_590.pth` (the base
  of the coarse model lineage). NOTE: the previous heads encoder was pretrained from the stock
  *general* checkpoint, so init is one more difference between the two encoders being compared.
  (A first launch from the general checkpoint was stopped at epoch 1 on 2026-11-23 at the user's
  request; its logs are in `runs/broad-pretrain-heads_aborted-general-init/`.)

**Stage 2:** `configs/finetune3dec-{broad,oldheads}.yaml`, run by `run_stage2_broad.sh`. Each encoder
FROZEN under 3 per-view decoders (interior / interior_details / cubemap), squeeze + decoders starting
from the same stock general decoder (cloned ×3) in both arms, so only the frozen backbone differs.
Data `data/interior_segmentation/finetuning.csv` (`tools/build_finetuning_csv.py`): train 17,601 / val
926 (checkpoint selection) / test 3,644. Same settings as the previous frozen-encoder experiment plus
the aspect + jpeg augs (in both arms): bs 8, view-homogeneous balanced batches, macro selection, ≤30 ep,
patience 6. Both best checkpoints are then scored on the test split with `tools/eval_views.py` and
compared image by image (`stage2_report.py`, paired bootstrap CIs).

**Test leakage (important):** the old encoder was pretrained on a *different random split*, so it
trained on **1,812 of the 3,644 test images** (interior 1,529/2,615, interior_details 79/813, cubemap
204/216 faces) and on 580 of the 926 val images. The new encoder trained on none of them. The fair
comparison is the **clean** subset (`old_encoder_seen=no`): interior 1,086, interior_details 734,
cubemap only 12 faces (2 panoramas) — so cubemap can't be compared fairly. Full-test numbers are
reported too, but they favour the old encoder.

**Confounds to keep in mind:** this run changes data *and* augmentations *and* adds a head at once,
so a gain answers "is the new recipe better" (and the init also differs, DIS-590 vs general), not "which change helped". Balanced sampling over 4
views oversamples the small views (cubemap 810 images ≈ 5.8× per epoch, exterior_details ≈ 4.4×).

```bash
uv run python tools/build_broad_pretrain_csv.py          # regenerate pretraining.csv + broad CSVs
uv run python train.py --config configs/broad-pretrain-heads.yaml
```

## Findings

**2026-11-25 — stage 1 done.** Ran all 28 epochs (from DIS-590). Best `best.pth` at **epoch 27:
macro 0.8183** on the stage-1 val slice — interior 0.7821, interior_details 0.8229,
exterior_details 0.7842, cubemap 0.8840. Scores rose through the relaxed-loss phase (ep 13: 0.7931 →
ep 27: 0.8183). These are on the 982-image stage-1 val set (new gold folders + exterior_details),
so they are **not** comparable to the 0.84 of earlier runs; the comparison is stage 2 on the test split.

## Result artifact

- Training log: `runs/broad-pretrain-heads.console.log`; checkpoint `runs/broad-pretrain-heads/best.pth`
  (gitignored). Results table added here when stage 2 is done.
