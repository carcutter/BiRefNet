# Frozen encoder + three per-view decoders: which pretraining gives the best encoder?

## Question

Used as a **frozen feature extractor** with three per-view decoders trained on top (interior /
interior_details / cubemap), which pretrained Swin-L encoder gives the best final boundary quality
(macro Contour_mIoU over the three views)? And does any multi-domain pretraining beat the stock
general BiRefNet encoder at all?

## Context

Stage 1 ([`docs/PRETRAIN_METHODS.md`](../../docs/PRETRAIN_METHODS.md), MODELS.md "Pretraining-method
experiments") fully finetuned the whole model on interior + interior_details + cubemap with three
different decoder stages and scored the *end-to-end* models: heads 0.8420 > baseline 0.8395 >
decoders 0.8389 (macro Contour_mIoU). That compared full models; it did not isolate how good each
run's **encoder** is as a reusable backbone. The deployment pattern we care about is a shared frozen
encoder with cheap per-view decoders (like the earlier decoder-only cubemap/closeup/ft-rim models),
so this experiment ranks the stage-1 encoders under exactly that use.

## Method

**Arms** (only the frozen backbone `bb.*` differs):

| arm | frozen encoder from |
|---|---|
| `general` (control) | stock `weights/BiRefNet-general-resolution_512x512-fp16-epoch_216.pth` (no multi-domain pretraining) |
| `baseline` | `runs/pretrain-method-baseline/best.pth` (ep36) |
| `heads` | `runs/pretrain-method-heads/best.pth` (ep34) |
| `decoders` | `runs/pretrain-method-decoders/best.pth` (ep37) |

**Identical everything else.** Every arm's squeeze block and three decoders start from the *same*
weights — the stock general decoder, cloned ×3 — so no arm gets a head start from a decoder already
co-trained with its encoder. Init checkpoints are built by `tools/merge_encoder_ckpt.py`
(backbone from the arm's run, everything else from the stock checkpoint, saved fp32).

**Training.** `freeze_bb: true` (195.2M frozen, 61.6M trainable: squeeze + 3 decoders),
`multidecoder_mode: decoders`, 1024² fp16, bs 8, ≤30 epochs, early stop patience 6.
**View-homogeneous batches** (`view_homogeneous_batches: true`): each batch is a single view, views
drawn equally often — so only one decoder runs per step (2.3× faster than running all three over a
mixed batch; output verified identical). Same sampler in every arm.

**Data.** Same 3-category split as stage 1 (`tools/build_pretrain_method_csv.py --present-only`):
13,280 train / 1,477 val — interior 7,497/833, interior_details 4,823/536, cubemap 960/108 (cubemap
val is pano-disjoint, 18 of 178 panos).

**Metric.** `best.pth` and the ranking use **macro Contour_mIoU** (unweighted mean of per-view
boundary IoU, ±4 px ring), so an encoder only wins by helping all three views. Caveats: one seed per
arm; cubemap val is small (108 faces / 18 panos), so cubemap numbers are the noisiest; and the stage-1
encoders saw this same training split during pretraining, while the stock encoder did not — that is
the point of the control, but it means "pretraining helps" is partly "pretraining saw the data".

**Reproduce**

```bash
bash run_frozen_encoders.sh          # builds init ckpts if missing, runs 4 arms sequentially
uv run python experiments/frozen-encoder-three-decoders/summarize.py   # -> results.csv + table
```

## Findings

**2026-11-17 — all four arms finished** (runs 2026-11-06 → 2026-11-10). Best-epoch Contour_mIoU,
sorted by macro (the selection metric):

| frozen encoder | **macro** | interior | interior_details | cubemap | best ep | epochs run |
|---|---|---|---|---|---|---|
| **heads** (3× 1×1 heads pretraining) | **0.8445** | **0.8243** | **0.8433** | **0.8660** | 26 | 30 |
| baseline (1-decoder pretraining) | 0.8428 | 0.8222 | 0.8428 | 0.8634 | 29 | 30 |
| decoders (3-decoder pretraining) | 0.8361 | 0.8194 | 0.8256 | 0.8633 | 16 | 22 (early stop) |
| general (control, no pretraining) | 0.8001 | 0.7779 | 0.7769 | 0.8456 | 27 | 30 |

1. **Multi-domain pretraining clearly helps.** Every pretrained encoder beats the stock general
   encoder by +0.036 to +0.044 macro, with the biggest gains on interior (+0.046) and
   interior_details (+0.066) and a smaller one on cubemap (+0.020). This is the one large, robust
   effect here. Caveat from Method: the pretrained encoders already trained on this split.
2. **The heads-pretrained encoder is best, but only marginally over baseline:** +0.0017 macro, and it
   leads on all three views. That gap is within what a single seed can produce, so heads ≈ baseline
   as a frozen backbone; heads is the safer pick since it also won stage 1 (0.8420 vs 0.8395).
3. **The decoders-pretrained encoder is clearly the weakest pretrained one** (−0.008 vs heads,
   mostly interior_details −0.018) and plateaued early (best ep 16, stopped at 22). A plausible reading:
   with three private decoders during pretraining, each view's specifics were absorbed by its own
   decoder, so the shared encoder was pushed less toward features that serve all views.
4. **Frozen heads encoder + 3 decoders (0.8445) slightly beats the stage-1 end-to-end heads model
   (0.8420)** — so a shared frozen encoder with per-view decoders costs nothing in quality here, which
   supports the shared-encoder deployment pattern.

**Recommendation:** use the `pretrain-method-heads` encoder as the frozen shared backbone. If the
heads-vs-baseline call matters, re-run those two arms with 1–2 more seeds before treating it as settled.

**2026-11-17 — follow-up: frozen heads encoder + 3 decoders vs the original heads model, per view.**
Both best checkpoints re-run over the same 1,477 val images with the training validation path
(`tools/eval_views.py`, reproduces the logged numbers: 0.8419 / 0.8445), then compared image by image
(`compare_paired.py`, 10k-sample bootstrap 95% CI over images). A = stage-1 heads model (encoder +
shared decoder + 3× 1×1 heads, end-to-end); B = frozen heads encoder + 3 per-view decoders.

| view | A original heads | B frozen enc + 3 dec | B − A [95% CI] | B better / A better / tie |
|---|---|---|---|---|
| interior (833) | 0.8189 | **0.8243** | **+0.0054 [+0.0038, +0.0071]** | 536 / 295 / 2 |
| interior_details (536) | 0.8419 | 0.8433 | +0.0013 [−0.0074, +0.0101] | 91 / 111 / 334 |
| cubemap (108) | 0.8650 | 0.8660 | +0.0010 [−0.0021, +0.0043] | 36 / 47 / 25 |
| **macro** | 0.8420 | 0.8445 | +0.0026 [−0.0006, +0.0057] | — |

- **Only interior improves significantly**: +0.0054, and B is better on 64% of interior images.
- **interior_details and cubemap: no detectable difference** (CIs straddle 0; A is actually better on
  more images in both, B's mean edge comes from a few larger wins).
- **Macro gain (+0.0026) is not significant** on this val set. Region metrics are identical
  (IoU ≈ 0.9955, F1 ≈ 0.9976, MAE ≈ 0.0038 for both; differences ≤ 3e-4).
- 310/536 interior_details and 24/108 cubemap images score a perfect 1.0 for both models (GT with
  essentially no boundary to score), so their effective sample sizes are ~226 and ~84.
- Same inference compute (encoder + one decoder per image); B stores 37M more parameters.
- Caveats: the CIs cover which images are in val, not training-seed variance; both checkpoints were
  selected on this same val set (equal optimistic bias).

Raw per-image results: [`eval/`](eval/); paired table: [`paired_heads_vs_frozen3dec.csv`](paired_heads_vs_frozen3dec.csv).

## Result artifact

- [`results.csv`](results.csv) — per arm: macro + per-view Contour_mIoU at the best epoch,
  regenerated by [`summarize.py`](summarize.py) from `runs/frozen-enc-<arm>.console.log`.
- Heavy artifacts (gitignored): checkpoints `runs/frozen-enc-<arm>/best.pth`, TensorBoard under
  `runs/frozen-enc-<arm>/tb/`, init checkpoints `runs/frozen-enc/enc-<arm>.pth`.
