# MODELS.md — trained model registry (v8 weights)

Per-model record of **data, architecture, losses, and augmentations** for every model version we
train. Exports live in the sibling weights tree:
`../interior-segmentation/models/v8/weights/<model-name>/` (no-sigmoid ONNX, fp32 + fp16).

> **Upkeep rule:** whenever a new model is trained (or an existing one is retrained/continued),
> add or update its entry below in the same turn — before/at export time. Record anything that
> differs from **Shared defaults**; if it matches, say "defaults". Keep the **Augmentation
> timeline** accurate so it's always clear which augs a run saw.

---

## Shared defaults — coarse BiRefNet (`task='General'`)

Unless an entry says otherwise, every **coarse** model uses these. (Refiners are a separate
architecture — see that section.)

- **Architecture:** BiRefNet, `bb=swin_v1_l` (Swin-L) encoder + `ASPPDeformable` decoder.
  - Multi-scale input `mul_scl_ipt='cat'` (backbone run at full + half res, concatenated).
  - Bilateral reference / gradient supervision `out_ref=True`; multi-scale supervision on.
  - Context concat `cxt_num=3`; squeeze `BasicDecBlk_x1`; `dec_blk=BasicDecBlk`.
  - Input **1024×1024**. Params: **encoder 195.2M / decoder 25.0M**.
- **Losses** (`lambdas_pix_last`, General): `bce×30`, `iou×0.5`, `mae×100`, `ssim×10` (others 0),
  plus `out_ref` gradient BCE (`criterion_gdt`). `finetune_last_epochs=-20` tapers pixel lambdas
  over the final 20 epochs (bce→0, iou×0.5, mae×0.9) — shows as `bce: 0` late in a run.
  - *window-blob* variants add an extra window-blob loss (weight 5.0) on a blob loss-weight map.
- **Optimizer / LR:** AdamW; `lr = 1e-5 × sqrt(batch/4)`, **constant** (milestone `1e5` never fires).
- **Mask binarization:** `mask_color_to_binary='auto'` (colored → red/green FG rule; B&W → white=FG).
- **Validation metric:** `Val/Contour_mIoU` (boundary IoU, ±4 px) selects `best.pth`; also IoU/F1/MAE.
- **Precision:** fp16 mixed precision on runs **2026-09-11+**; earlier runs fp32.
- **Logging:** MLflow + TensorBoard → `runs/<run>/tb/`.

## Augmentation timeline (global `config.preproc_methods`, training only)

- **Before 2026-09-07:** `flip`, `enhance`, `rotate` (±15°), `blur`, `crop` (pre-existing).
  **No letterbox, no half-size zoom crop.**
- **2026-09-07 (`f7a445e`) onward:** added **half-size crop** (0.5× zoom, p=0.3) and **letterbox**
  (WHITE bars on image / BLACK bars on mask, top+bottom, 5–30% of H, p=0.3). Current set:
  `[flip, enhance, rotate, blur, crop(half), letterbox]`.
- **Rule of thumb:** a run trained **on/after 2026-09-07 → has letterbox + half-crop**; before → not.
- **2026-09-25 onward (opt-in knobs, per-run via CLI/YAML):**
  - `letterbox_fg=true` → **foreground-bar** letterbox variant: bars on **top/bottom OR left/right**
    (random), **black OR white** (random), and the mask is **foreground on the bars** (teaches
    matte bars = FG). `letterbox_prob` sets its probability. Default (flag off) = the background-bar
    letterbox above.
  - `crop_frac_area=true` → the runtime wheel/random crop draws its size as a fraction of image
    **AREA** (e.g. 40–70% area) instead of per-side.
  - `preproc_methods` is now overridable per-run (drop/keep specific augs).
- **2026-11-23 — two new opt-in augs** (off unless listed in `preproc_methods`; record per run):
  - `aspect` — aspect-ratio robustness: with `aspect_prob` (default 0.3), crop a random box whose
    width/height ratio is log-uniform in `aspect_range` (default 0.5–2.0, in model-input pixels) and
    keeps ≥ `aspect_min_area` (0.5) of the frame, then stretch it back to square — the same squash a
    differently-shaped photo gets from the standard stretch-resize. For a 4:3 source that spans
    ~2:3 portrait to ~8:3 wide. Geometric (image+mask+weight share the box).
  - `jpeg` — compression robustness: with `jpeg_prob` (default 0.5), re-encode the image at JPEG
    quality uniform in `jpeg_quality` (default 70–95), image only, applied last. Applied after the
    resize, so it is stronger than deployment's full-res q90-then-downsample (conservative cover).

---

## Coarse full-model lineage (encoder + decoder trained)

Architecture & losses = **Shared defaults** unless noted. "Augs" per the timeline above.

| Export name | Trained | Base / resume | Data (CSV) | Split | bs · prec | Epochs | Augs | Result (Contour_mIoU) |
|---|---|---|---|---|---|---|---|---|
| `coarse-swin-l` | 2026-06 | BiRefNet-DIS-590 → self | `index.csv` (interior) | 80/20 | 2 · fp32 | →640 | ❌ | not logged |
| `coarse-swin-b` | 2026-06 | — (Swin-B variant, `bb=swin_v1_b`) | interior | — | — | — | ❌ | details not captured |
| `coarse-swin-l-4x3` | 2026-06 | BiRefNet-DIS-590 | `index.csv` | 80/20 | 2 · fp32 | →640 | ❌ | not logged · **1024×768 (4:3)** |
| `coarse-swin-l-4x3-1MP` | 2026-06 | self (4x3) 625 | `index.csv` | 80/20 | 2 · fp32 | →640 | ❌ | not logged · **1152×864 (~1MP 4:3)** |
| `coarse-swin-l-window-blob-from-dis` | 2026-07 | BiRefNet-DIS-590 | `train_interior_rims_refinement.csv` | 80/20 | 2 · fp32 | →690 | ❌ | not logged · **+window-blob loss** |
| `coarse-swin-l-window-blob` | 2026-07 | self 640 | `train_interior_rims_refinement.csv` | 80/20 | 2 · fp32 | →690 | ❌ | not logged · **+window-blob loss; `epoch_685` = shared encoder base** |
| `coarse-swin-l-window-blob-ft-rim` | 2026-08-18 | window-blob | rim + detail data | — | 2 · fp32 | — | ❌ | rim/detail fine-tune. **Its `.pth` == `runs/coarse-swin-l-window-blob/epoch_685.pth`** (per the ft-rim ONNX sidecar `checkpoint` field); run dir cleaned |
| `coarse-swin-l-window-blob-ft-refinement` | 2026-07-30 | window-blob | rim **+ details** | — | 2 · fp32 | — | ❌ | broader refine of ft-rim (run dir cleaned) |
| `coarse-swin-l-det-roof-cons` | 2026-07-29 | window-blob-from-dis 659 | `train_interior_rims_refinement.csv` | 80/20 | 2 · fp32 | →690 | ❌ | **window-blob loss REMOVED (noblob)**; run dir = `coarse-swin-l-from-dis-noblob`; base for the ft-decoder family |
| `coarse-swin-l-add-old-details` | 2026-09-08 | from DIS 590 (resume 641) | `data_link/train/index.csv` | 90/10 | 2 · **fp16** | →690 | ✅ | **0.7917 @ 656** (early-stopped) |
| `extended_dataset` | 2026-09-10 | window-blob `epoch_685` | `data_link/train/index.csv` | 90/10 | 2 · **fp16** | →785 | ✅ | run dir = `coarse-swin-l-extended-from-ftrim` |

## Decoder-only specializations (encoder FROZEN, `freeze_bb=true`)

Shared frozen Swin-L encoder; only the 25.0M decoder trains. Architecture & losses = defaults.

| Export name | Trained | Encoder base | Data (CSV) | Split | bs · prec | Epochs | Augs | Result (Contour_mIoU) |
|---|---|---|---|---|---|---|---|---|
| `ft-decoder/interior` | 2026-08-25 | from-dis-noblob 690 | `ft_decoder_interior.csv` (interior_train + kw2622 + kw2624) | 80/20 | 2 · fp32 | →730 | ❌ | **0.8680 @ 693** |
| `ft-decoder/cubemap` | 2026-08-25 | from-dis-noblob 690 | `ft_decoder_cubemap.csv` (notbg cube imgs + interior_360_cube masks) | 80/20 | 2 · fp32 | →730 | ❌ | **0.8406 @ 729** |
| `ft-decoder/details` | 2026-08-26 | from-dis-noblob 690 | `ft_decoder_details.csv` (detail_crops rims/wheels) | 80/20 | 2 · fp32 | →730 | ❌ | **0.8366 @ 730** |
| `coarse-swin-l-decoder-closeup` | 2026-09-10 | window-blob 685 | `details_closeup.csv` | 90/10 | 2 · fp16 | →735 | ✅ | **0.7711 @ 732** (old data) |
| `coarse-swin-l-decoder-closeup-newdata` | 2026-09-14→16 | window-blob 685 | `details_closeup_newdata.csv` — ALL details (incl. full kw2628) + 20% gold interior, **8,944 pairs** | 90/10 (tile) | 8 · fp16 | 686→735, then **+30 → 762** | ✅ | **0.8156 @ 757** (`best.pth`) |
| `coarse-swin-l-decoder-cubemap` | 2026-09-22→23 | window-blob 685 | `interior_360_cube` cube faces (masks projected from `interior_360/masks`), **1,068 faces / 178 panos** | **80/20 pano-level** (`train_csv`/`val_csv`, zero pano overlap) | 8 · fp16 | 686→735 | ✅ | **0.7852 @ 726** (pano-disjoint) |
| `coarse-swin-l-decoder-ftrim-gold-ext` | 2026-09-25→27 | **ft-rim** (window-blob 685) | `ftrim_gold_plus_exterior.csv` — ALL interior gold (8 subdirs, 14,890) + **30%** of `details/exterior_originals` train (337, seed 42), **15,227 pairs** | 90/10 | 8 · fp16 | 686→735 (50 ep) | ✅✱ | **0.8314 @ 734** |
| `coarse-swin-l-decoder-strip` | 2026-10-14 | window-blob 685 | `interior_360_notbg_strip` — equirect sliced into **4 square 1:1 tiles** (make_360_tiles strip, aspect 1.0, overlap 0.5, cyclic), **712 tiles / 178 panos** | **80/20 pano-level** (`train_csv`/`val_csv`, **same panos as cubemap**) | 8 · fp16 | 686→**696** (early-stop) | ✅ | **0.8055 @ 686** |

- `runs/coarse-swin-l-decoder-only` (not separately exported): frozen-encoder decoder on the combined
  `train_interior_rims_refinement.csv` (80/20, from-dis-noblob 690 base) — the precursor experiment
  before splitting into the interior/cubemap/details buckets.

### Notes on the newest two (flagship detail)
- **decoder-closeup-newdata:** masks mixed conventions (white detail masks + red/green gold) → `'auto'`
  binarization. The +30 continuation retrained on the *updated* details (kw2628 moved in, full-size);
  0.8156 is on the harder post-update val slice (not comparable to the stage-1 0.8379 on old data).
- **decoder-cubemap:** cube masks made with `interior_segmentation.cubemap.equirect_to_faces`
  (gnomonic, face_size 1024, nearest for masks); regenerated images were pixel-identical to the
  existing cube images (verified |Δ|=0). Pano-level split added via new `--train_csv/--val_csv`.
- **decoder-strip:** same experiment as decoder-cubemap but tiling the equirect into **4 overlapping
  square 1:1 strips** instead of 6 cube faces (`make_360_tiles.py --method strip --aspect 1.0
  --overlap 0.5`; for a 2:1 image, `n=round(2/(1−overlap))=4`, tiles at x=0,H/2,H,3H/2, cyclic wrap).
  Square 2976² tiles, masks keep source RGB polarity (auto-binarized). Uses the **same 142/36 pano
  split** as the cubemap run → directly comparable (strips vs cube faces, same base/recipe/augs).
  - **Done:** best **Val/Contour_mIoU = 0.8055 @ epoch 686** — the *first* validation; 50 epochs of
    strip-tile finetuning never beat the ft-rim base's zero-shot score on strips, so early-stopping
    fired at epoch 696. Exported no-sigmoid fp32+fp16 (parity OK). NB: absolute metric is **not**
    directly comparable to cubemap's 0.7852 (different tile geometry/val tiles — cube faces vs square
    strips of the same panos); the finding is that decoder finetuning didn't help on strips.
  - **Head-to-head (same 36 test panos, each via its OWN pipeline, reassembled to full equirect,
    scored @2048×1024):** cubemap IoU **0.9832** / F1 0.9909 / **Bound-IoU 0.7411**; strip 0.9765 /
    0.9871 / 0.6879; whole-image ft-rim (ref) 0.9785 / 0.9880 / 0.6621. **Cubemap wins on every
    metric, decisively on boundaries;** strip is even slightly below the whole-image baseline on
    region IoU. → Use the **cubemap** approach for 360. (script: scratchpad `compare_360.py`.)
- **decoder-ftrim-gold-ext** (✱ special augs): decoder-only continuation of **ft-rim**.
  - Augs = `flip, enhance, rotate, blur` + **foreground letterbox** (`letterbox_fg=true`,
    `letterbox_prob=0.5`: random top/bottom OR left/right bars, black OR white, **GT foreground on
    the bars**). The default half-size `crop` is dropped.
  - Exterior rows (`details/exterior_originals`, red=FG masks) carry `wheel_boxes` → runtime crop at
    load: **50% centred on a random wheel, 50% random**, size **40–70% of image AREA**
    (`crop_frac_area=true`). Gold rows have no wheel_boxes → never cropped.
  - Enabled by new per-run flags in `train.py`: `--preproc_methods --letterbox_fg --letterbox_prob
    --crop_frac_area` (+ `--train_csv/--val_csv`).
  - **Done:** best **Val/Contour_mIoU = 0.8314 @ epoch 734** (final ep735: IoU 0.9954, F1 0.9977,
    MAE 0.0037; n=1523). Exported no-sigmoid fp32+fp16 to the weights tree (parity OK).

## Refiner stage (separate architecture — NOT BiRefNet coarse)

Second-stage mask refiners over **cropped windows** around predicted blobs. SMP-style
encoder–UNet decoder; ImageNet-initialized encoder. Input **512×512**, fp32/bf16, data
`data/processed/blob_crops.csv` (80/20, seed 42). Mask-refiner variants take a **4-ch input**
(crop RGB + degraded mask, `use_mask_input=true`); crop-only variants are 3-ch RGB.

| Export name | Trained | Encoder | Input | bs | Epochs | Notes |
|---|---|---|---|---|---|---|
| `refiner-efficientnet-b4` | 2026-06-13 | efficientnet-b4 | 512 · 4ch | 16 | →200 | RGB + degraded mask |
| `refiner-efficientnet-b4-crop-only` | 2026-06 | efficientnet-b4 | 512 · 3ch | 16 | →200 | RGB only (no mask input) |
| `refiner-efficientnet-b4-delta-loss` | 2026-06-08 | efficientnet-b4 | 512 · 4ch | 16 | →200 | delta-loss variant (supervise mask *change*) |
| `refiner-resnet50` (run) | 2026-06-05 | resnet50 | 512 · 4ch | 32 | →200 | probe experiment |
| `refiner-birefnet-resume` | 2026-06 | BiRefNet-init refiner | 512 | — | — | refine-crops from a BiRefNet ckpt (`ckpts/interior-ft/epoch_645`) |
| `refiner-efficientnet-b4-crop-only` (weights) | 2026-06 | efficientnet-b4 | 512 · 3ch | 16 | →200 | exported crop-only refiner |

> Refiner max-batch (L40S, resnet34-UNet @512 fp32): ceiling 96 / recommended 86 (see memory).

## Multi-domain (multi-view) models

Branch `feat/multi-domain-segmentation` generalizes the finetune to one segmenter across all views
(`interior`, `interior_details`, `exterior`, `exterior_details`, `interior_360`). See
[`docs/MULTIDOMAIN.md`](docs/MULTIDOMAIN.md) for the data plan, training knobs and experiment matrix
(E1/E2/E3). Phase-0 infrastructure (view column, per-view balanced sampling, stratified split,
per-view/macro metrics, `tools/build_multidomain_csv.py`) is in place and default-off.

Register every multi-domain model here with the shared column schema **plus a per-view result
column**, noting the view mix in Data, the sampler (`balance_views`), split (`stratify_split`) and
selection metric (`val_select_metric`), and any decoder-architecture change (E2/E3):

| Export name | Trained | Encoder base | Data (views & mix) | Split | Sampler / select | bs · prec | Epochs | Result (macro Contour_mIoU; per-view) |
|---|---|---|---|---|---|---|---|---|
| _(none yet)_ | | | | | | | | |

### Pretraining-method experiments (full finetune; decoder-architecture comparison)

Which per-view output architecture generalizes best when finetuning the WHOLE model on all image
types at once? Three runs identical except the decoder stage — see [`docs/PRETRAIN_METHODS.md`](docs/PRETRAIN_METHODS.md).
**Shared:** stock general Swin-L init (`weights/BiRefNet-general-...-epoch_216.pth`), full finetune
(encoder trained), 1024² fp16 **bs=2**, 3 categories **interior 8,330 / interior_details 5,359 /
cubemap 1,068** (13,280 train / 1,477 val; cubemap val pano-disjoint), balanced per-view sampling,
**macro Contour_mIoU** selection, ≤40 ep + early stop. Heads/decoders cloned from the pretrained
single decoder at init.

| Experiment | Config | Architecture | Params | Result (macro; per-view interior / interior_details / cubemap) |
|---|---|---|---|---|
| baseline | `pretrain-method-baseline.yaml` | 1 shared decoder + 1 head | 220.2M | 0.8395 @ ep36; 0.8168 / 0.8403 / 0.8615 |
| 3× heads | `pretrain-method-heads.yaml` | shared decoder + 3× 1×1 output heads | 220.2M | **0.8420 @ ep34** 🥇; 0.8189 / **0.8419** / **0.8651** |
| 3 decoders | `pretrain-method-decoders.yaml` | shared encoder + 3 full decoders | 256.8M | 0.8389 @ ep37; **0.8218** / 0.8302 / 0.8647 |

All three ran the full 40 epochs (best kept improving late; early stop never fired). **Verdict: 3× heads best on macro** (+0.0025 vs baseline, +0.0031 vs decoders) at baseline cost; 3 decoders learned fastest early (0.819 vs ~0.80 @ ep13) but finished level with baseline, and only wins on interior. Margins are small (~0.003) — single seed, so treat as weak evidence.

### Frozen-encoder comparison (stage 2: which pretraining gives the best frozen encoder?)

See [`experiments/frozen-encoder-three-decoders/`](experiments/frozen-encoder-three-decoders/README.md).
Frozen Swin-L backbone (`freeze_bb`, 195.2M) + **3 per-view decoders** (interior / interior_details /
cubemap, `multidecoder_mode: decoders`, 61.6M trainable incl. squeeze). Only the backbone differs per
arm; squeeze + decoders start from the **stock general decoder cloned ×3** in every arm. Same 3-category
data/split as stage 1, 1024² fp16 **bs 8**, **view-homogeneous balanced batches** (1 decoder per step),
macro Contour_mIoU selection, ≤30 ep + early stop (patience 6). Default augs (no letterbox_fg).

| Arm | Config | Frozen encoder | Result (macro; interior / interior_details / cubemap) |
|---|---|---|---|
| general (control) | `frozen-enc-general.yaml` | stock general Swin-L | 0.8001 @ ep27; 0.7779 / 0.7769 / 0.8456 |
| baseline | `frozen-enc-baseline.yaml` | pretrain-method-baseline ep36 | 0.8428 @ ep29; 0.8222 / 0.8428 / 0.8634 |
| heads | `frozen-enc-heads.yaml` | pretrain-method-heads ep34 | **0.8445 @ ep26** 🥇; **0.8243 / 0.8433 / 0.8660** |
| decoders | `frozen-enc-decoders.yaml` | pretrain-method-decoders ep37 | 0.8361 @ ep16 (early stop ep22); 0.8194 / 0.8256 / 0.8633 |

**Verdict:** pretraining matters (+0.036–0.044 macro over the stock encoder); heads-pretrained encoder best but only +0.0017 over baseline (single seed); decoders-pretrained encoder weakest. Checkpoints: `runs/frozen-enc-<arm>/best.pth`.

### Broad encoder pretraining (heads mode, more data)

See [`experiments/broad-pretraining/`](experiments/broad-pretraining/README.md). Stage-1 heads recipe
(full finetune from **BiRefNet-DIS-epoch_590** (public DIS Swin-L), 1024² fp16 bs 2, balanced per-view sampling, macro
selection) on **`data/interior_segmentation/pretraining.csv`**: 18,668 train / 982 val — interior
11,783 (8 gold folders + 135 equirect panos) · interior_details 5,008 · exterior_details 1,067 ·
cubemap 810. **4 heads** (interior / interior_details / exterior_details / cubemap). Augs: default
set **+ aspect (p .3, 0.5–2.0) + jpeg (p .5, q 70–95)**. 28 ep (step-matched to the 40-ep heads run),
relaxed-loss phase last 14 ep, early stop patience 8.

| Model | Config | Result (macro; per-view on stage-1 val) |
|---|---|---|
| broad-pretrain-heads | `broad-pretrain-heads.yaml` | **0.8183 @ ep27** (ran all 28 ep; finished 2026-11-25); interior 0.7821 / interior_details 0.8229 / exterior_details 0.7842 / cubemap 0.8840 — stage-1 val (982 imgs), not comparable to earlier val sets |
| broad-pretrain-heads-cont | `broad-pretrain-heads-cont.yaml` | **0.8296 @ ep37** (early-stopped ep45, finished 2026-12-01; +0.0113 over ep27); interior 0.7966 / interior_details 0.8472 / exterior_details 0.7850 / cubemap 0.8895 on stage-1 val. Plateaued ~0.825 over ep38–45. `best.pth` = ep37. Continues `epoch_28.pth` for up to 30 more epochs (29–58), early stop patience 8, because stage-1 val macro was still rising at ep 28 (+0.005 / 10 ep over the last 10) while the old heads encoder had plateaued. Same data/augs/heads; relaxed-loss phase throughout, decay continued from ep 28 (`relaxed_epochs_done: 14`); AdamW moments restart (not in checkpoints). Run dir `runs/broad-pretrain-heads-cont/` |

### Broad pretraining — stage 2 (frozen encoder + 3 per-view decoders)

Old vs new heads encoder, each FROZEN under 3 decoders (interior / interior_details / cubemap; squeeze +
decoders from the stock general decoder cloned ×3 in both arms). Data `data/interior_segmentation/finetuning.csv`
(`tools/build_finetuning_csv.py`): train 17,601 / val 926 / **test 3,644** (never trained on). 1024² fp16
bs 8, view-homogeneous balanced batches, augs default + aspect + jpeg, macro selection, ≤30 ep, patience 6.
**Test leakage:** the old encoder pretrained on 1,812 of the 3,644 test images (different random split) —
compare on the **clean** subset (`old_encoder_seen=no`: interior 1,086 · interior_details 734 · cubemap 12).

| Arm | Config | Frozen encoder | Result (test macro; clean-test macro) |
|---|---|---|---|
| broad | `finetune3dec-broad.yaml` | broad-pretrain-heads ep27 (DIS-590 init) | best val 0.8355 @ ep24 (ran all 30 ep); test macro 0.8174; **clean-test macro 0.8003** |
| broadcont | `finetune3dec-broadcont.yaml` | broad-pretrain-heads-cont ep37 (0.8296 stage-1 val) — init `runs/frozen-enc/enc-broad-heads-cont.pth` (bb.* from cont best.pth, all other tensors identical to enc-broad-heads.pth) | best val 0.8401 @ ep19 (early-stopped ep25); test macro 0.8219; **clean-test macro 0.8055**; otherwise identical to `broad` |
| oldheads | `finetune3dec-oldheads.yaml` | pretrain-method-heads ep34 (general init) | best val 0.8537 @ ep22 (early-stopped ep28; val leak-inflated); test macro 0.8401; **clean-test macro 0.8098** |

Clean-test B−A (broad − old): macro −0.0095 [−0.0251, +0.0013], interior −0.0063 [−0.0129, +0.0002],
interior_details −0.0029 [−0.0145, +0.0087]; cubemap n=12, not comparable (`experiments/broad-pretraining/results_clean.csv`).
Clean-test broadcont − old: macro −0.0043 [−0.0142, +0.0041], interior +0.0031 [−0.0034, +0.0096],
interior_details −0.0033 [−0.0180, +0.0110] (`results_clean_broadcont.csv`). Clean-test broadcont − broad (longer
stage-1 pretraining alone): macro +0.0052 [−0.0009, +0.0131], interior +0.0094 [+0.0047, +0.0142], interior_details −0.0004.

### Broad pretraining — stage 3 (short full-finetune "alignment")

Starts from each stage-2 `best.pth`, **unfreezes the encoder** and trains encoder + 3 decoders together:
5 ep, lr 1e-6 (stage 2 was 1.41e-5 decoder-only), batch 2, no early stop, ckpt every epoch. Same data /
augs / views / macro selection as stage 2. Loss stays in the relaxed phase, decay continued from each
arm's best stage-2 epoch (`relaxed_epochs_done`). Run back-to-back on one L40S (~1.6 h/epoch each).

| Arm | Config | Init | Result (test macro; clean-test macro) |
|---|---|---|---|
| align-oldheads | `align-oldheads.yaml` | finetune3dec-oldheads best (ep22; 12 relaxed ep) | best val 0.8536 @ ep3 (stage-2 0.8537); test macro 0.8437; **clean-test macro 0.8151** (+0.0053 [+0.0014, +0.0091] vs frozen; interior_details +0.0127 sig.) |
| align-broadcont | `align-broadcont.yaml` | finetune3dec-broadcont best (ep19; 9 relaxed ep) | best val 0.8364 @ ep5 (stage-2 0.8401); test macro 0.8242; **clean-test macro 0.8058** (+0.0003 [−0.0033, +0.0038] vs frozen) |

Clean-test align-broadcont − align-oldheads: macro −0.0093 [−0.0210, −0.0007], interior +0.0027 [−0.0040, +0.0094],
interior_details −0.0133 [−0.0270, −0.0002] (`experiments/broad-pretraining/results_clean_align-oldheads_vs_align-broadcont.csv`).
Alignment helped the old encoder (mainly interior_details) but not the broad one, so the gap re-opened.

### Controlled "more data" pretraining (same conditions, only data differs)

See [`experiments/controlled-data-pretraining/`](experiments/controlled-data-pretraining/README.md).
Stage 1 heads mode, **3 heads** (interior / interior_details / cubemap), init **stock general**
(`runs/frozen-enc/enc-general.pth`), augs default **+ jpeg only**, bs 2, 1024² fp16, balanced sampling,
macro selection on a **shared 633-image val**, **step-matched** (~298k steps, relaxed loss = second
half), no early stop. Stage 2: frozen encoder + 3 decoders (stock general decoder ×3), finetuning.csv,
default + jpeg, bs 8, ≤30 ep, patience 6. Scored on the full test split (3,644, unseen by both).

| Model | Config | Data / schedule | Result |
|---|---|---|---|
| ctrl-pretrain-A | `ctrl-pretrain-A.yaml` | old sources, 12,131 train (interior 6,313) · 49 ep × 6,065 | _running_ |
| ctrl-pretrain-B | `ctrl-pretrain-B.yaml` | more data, 17,601 train (interior 11,783) · 34 ep × 8,800 | _queued_ |
| ctrl-finetune-A | `ctrl-finetune-A.yaml` | frozen ctrl-pretrain-A + 3 decoders | _queued_ |
| ctrl-finetune-B | `ctrl-finetune-B.yaml` | frozen ctrl-pretrain-B + 3 decoders | _queued_ |

## External / third-party

- **`PDFNet`** (2026-06-25): third-party salient-object/segmentation network kept in the weights
  tree for comparison — **not trained in this repo**; architecture/data/losses per its own upstream.

---

*Metrics marked "not logged" are older runs whose training logs were pruned; values recovered from
`config.resolved.yaml`, checkpoint dates, and git history. Fill in if ever retrained under this log.*
