# Pretraining-method experiments — best per-view decoder architecture

**Question.** When finetuning the *whole* encoder-decoder BiRefNet on all car image types at once,
what output-stage architecture generalizes best across the categories?

Three experiments, identical in everything except the decoder architecture:

| # | Experiment | `configs/` | Architecture |
|---|---|---|---|
| 1 | **Baseline** | `pretrain-method-baseline.yaml` | one shared decoder + one output head (standard BiRefNet). |
| 2 | **3× 1×1 heads** | `pretrain-method-heads.yaml` | one shared decoder trunk, **three 1×1 output convs** (one per view), routed per sample. |
| 3 | **3 full decoders** | `pretrain-method-decoders.yaml` | shared encoder, **three full decoders** (one per view), routed per sample. |

All three: **full finetune** (encoder trained, no `freeze_bb`) from the **stock general BiRefNet
Swin-L** base (`weights/BiRefNet-general-resolution_512x512-fp16-epoch_216.pth`), 1024², fp16,
**bs=2** (bs>2 OOMs the 3-decoder variant on a 46 GB L40S — the shared bs keeps the comparison
fair), AdamW, up to 40 epochs with early stopping (patience 8). The per-view heads/decoders are
**initialized by cloning the pretrained single decoder**, so every view starts identical and
specializes from there.

## Data — 3 categories (present on disk, built by `tools/build_pretrain_method_csv.py --present-only`)

| category | source | train | val | total |
|---|---|---|---|---|
| `interior` | `index.csv` (gold interior shots) | 7,497 | 833 | 8,330 |
| `interior_details` | kw2628 closeups + kw2624 refinement + `details/old_dataset` (broad) | 4,823 | 536 | 5,359 |
| `cubemap` | `interior_360` cube faces (newdata), **split pano-level** | 960 | 108 | 1,068 |
| | **total** | **13,280** | **1,477** | **14,757** |

Categories are disjoint, exterior-free. The cubemap val split is **pano-disjoint** (18 of 178 panos
held out) so cube faces of one 360 don't leak across train/val; interior / interior_details are split
90/10 at random per view.

## Training & selection

- **Balanced per-view sampling** (`balance_views: true`) — each category drawn equally often, so the
  minority views (cubemap, details) drive the per-view heads/decoders as much as interior does.
- **Macro selection** (`val_select_metric: macro`) — `best.pth` is chosen on the *unweighted mean of
  per-view Contour_mIoU*, so a method wins only by doing well on **all** categories, not by acing the
  majority view. Validation also logs `Val/Contour_mIoU/<view>` and `Val/Contour_mIoU_macro`.

## Routing (how a sample reaches its view's head/decoder)

The dataset tags each training sample with its view id (`config.multidecoder_views` order). It is
threaded into `BiRefNet.forward(x, view_ids=...)`:
- **heads**: every 1×1 head runs over the batch (cheap); each sample gathers its own head's output.
- **decoders**: every decoder runs over the full batch; each sample gathers its own decoder's output
  (full-batch forward keeps BatchNorm valid — a size-1 per-view sub-batch would crash the ASPP BN).
Unselected outputs get no gradient, so routing is exact (verified: excluding a view ⇒ that
head/decoder receives zero gradient).

## Run

```bash
# sequential (one GPU): baseline -> heads -> decoders, each with early stopping
bash run_pretrain_methods.sh
# or individually
uv run python train.py --config configs/pretrain-method-<baseline|heads|decoders>.yaml
```

Metrics land in `runs/pretrain-method-<x>/` (TensorBoard + MLflow). Compare the best
`Val/Contour_mIoU_macro` and the per-view breakdown across the three to pick the winning method.

## Caveats

- `interior_details` uses the **broad** definition (includes `details/old_dataset`, a legacy
  VIN-named detail set of uncertain interior/exterior purity) — per the experiment's data choice.
- bs=2 is small (full-model @1024 memory). All three share it, so the comparison stays fair, but
  absolute numbers would differ at larger batch size.
