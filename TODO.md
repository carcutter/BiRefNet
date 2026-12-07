- [ ] Randomly drop the masks of the crops to make the model not rely too much on the masks

## Pretraining-method experiments (full finetune; decoder-architecture comparison) — DONE (heads best)

Goal: best per-view output architecture when finetuning the whole model on interior +
interior_details + cubemap at once. All from stock general Swin-L, bs=2 @1024, balanced sampling,
macro selection. See docs/PRETRAIN_METHODS.md; run via `run_pretrain_methods.sh`.
- [x] 1. baseline — 1 shared decoder (`pretrain-method-baseline.yaml`)
- [x] 2. 3× 1×1 output heads (`pretrain-method-heads.yaml`)
- [x] 3. 3 full decoders (`pretrain-method-decoders.yaml`)
- [x] Compare best `Val/Contour_mIoU_macro` + per-view breakdown; record winners in MODELS.md.

## Frozen-encoder comparison (stage 2) — DONE (heads encoder best; pretraining +0.04 over stock)

Which stage-1 encoder is best as a frozen feature extractor for 3 per-view decoders?
See experiments/frozen-encoder-three-decoders/; run via `run_frozen_encoders.sh`.
- [x] general (control) · [x] baseline · [x] heads · [x] decoders
- [x] Fill Findings + MODELS.md from `summarize.py`.
- [ ] Optional: re-run heads + baseline arms with 1–2 extra seeds to settle the +0.0017 gap.

## Broad encoder pretraining — stage 1 done, stage 2 next

See experiments/broad-pretraining/. Heads mode on pretraining.csv (18,668 imgs, 4 heads, aspect+jpeg augs).
- [x] Stage 1: `broad-pretrain-heads.yaml` (0.8183 @ ep27, stage-1 val)
- [ ] Stage 2 RUNNING: `run_stage2_broad.sh` (finetune3dec-broad, then finetune3dec-oldheads, then test eval)
- [ ] Score both on the untouched test split (`broad_pretrain_test.csv`); fill Findings + MODELS.md

## Controlled "more data" pretraining — RUNNING

See experiments/controlled-data-pretraining/; `run_ctrl_pretraining.sh` (stage 1 A, B → stage 2 A, B → test eval).
- [ ] Stage 1 A (old data) · [ ] Stage 1 B (more data)
- [ ] Stage 2 A · [ ] Stage 2 B
- [ ] Test report (results_test.csv); fill Findings + MODELS.md

## Experiments — shared encoder across the 4 views

Views: **interior**, **interior details**, **exterior**, **exterior details**.
Common protocol for every experiment below:
- Same Swin-L BiRefNet base, 1024×1024 input, fp16, same train/val CSV split, with a `view` column.
- Per-view balanced sampling in the joint arms, so no single view dominates the encoder.
- Report per-view `Val/Contour_mIoU` (primary), IoU, F1 and MAE, plus a crop on window/glass regions
  (that's where the label definitions conflict: glass is BG in interiors, FG in exteriors).
- Also record params, export size and inference latency (one shared encoder vs four full models).
- Each experiment gets its own `experiments/<name>/` folder and a MODELS.md entry for every trained model.

- [ ] **E1 — Joint encoder + per-view decoders vs four full specialist models.**
      Question: does a shared encoder with one decoder per view match or beat four
      independently trained full models?
  - [ ] Arm A (baseline): 4 full BiRefNet models, each trained end-to-end on its own view only.
  - [ ] Arm B: 1 encoder trained jointly on all 4 views, then frozen; 4 decoders fine-tuned, one per view.
  - [ ] If B loses on one view only, retry B with the last Swin stage unfrozen at a low LR
        during the per-view stage before concluding.

- [ ] **E2 — How the joint encoder is trained: single decoder then specialize, or multi-head from the start.**
      Question: does it matter whether the joint encoder sees one shared decoder (conflicting labels
      across views) or a separate decoder head per view while it is being trained?
  - [ ] Arm B1: joint encoder + **single shared decoder** on all views → freeze encoder →
        fine-tune 4 per-view decoders.
  - [ ] Arm B2: joint encoder + **4 decoder heads trained simultaneously** (each loss only on its
        own view's samples) → optionally a short per-view decoder fine-tune.
  - [ ] Compare per-view metrics after specialization, and the frozen encoder's quality on its own
        (fit an identical fresh decoder on each view and compare).

- [ ] **E3 — Conditioning vector + single decoder vs per-view decoders.**
      Question: can one decoder conditioned on the view (e.g. FiLM γ/β from a learned view
      embedding) replace four separate decoders?
  - [ ] Arm C: joint encoder + 1 decoder conditioned on a view id (decoder/squeeze FiLM),
        trained on all views.
  - [ ] Variant C-pred: the view is predicted from `x4` (aux classifier head) instead of given as
        an input, so there's no extra ONNX input.
  - [ ] Compare against the best of E1-B / E2-B1 / E2-B2 on per-view metrics, and report
        params/latency (1 encoder + 1 decoder vs 1 encoder + 4 decoders).
