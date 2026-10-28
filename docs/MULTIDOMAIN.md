# Multi-domain car segmentation

This branch (`feat/multi-domain-segmentation`) generalizes the interior-only finetune into a
**multi-domain** (multi-view) segmenter: one task — foreground car region vs background — trained
across several image distributions that look very different but share that task.

## Views (domains)

| view               | what it is                                               | on disk (data_link)                                  |
|--------------------|----------------------------------------------------------|------------------------------------------------------|
| `interior`         | cabin shots, the interior "gold" dataset                 | `gold_dataset/kw*_interior_segmentation/`            |
| `interior_details` | interior close-ups / refinement crops                    | `details/kw*_closeups`, `details/*refinement*`       |
| `exterior`         | full exterior car shots                                  | `details/exterior_originals/`, `exterior_details/`   |
| `exterior_details` | exterior close-ups / rim & wheel crops                   | `details/cropped_exterior_images/` (+ `wheel_boxes`) |
| `interior_360`     | 360° panoramas: equirectangular, cube faces, square strips | `interior_360/`, `processed/interior_360_*`        |

The canonical vocabulary lives in [`view_mapping.py`](../view_mapping.py) (`VIEWS`). Why these
matter: the **label definitions conflict across views** — e.g. glass/windows are background in
interiors but foreground on exteriors — so a single model must either learn view-aware behaviour
or be specialized per view. That tension is what the experiments below probe.

## How a row gets its view

Each training CSV row resolves to a view, in order of preference:
1. an explicit **`view` column** (authoritative — written by `tools/build_multidomain_csv.py`);
2. else derived from the legacy **`dataset` column** + image path via `view_mapping.canonical_view`
   (a conservative heuristic fallback; see its docstring).

Assemble a multi-domain index from per-view sources:

```bash
python tools/build_multidomain_csv.py \
  --source interior=data/interior_segmentation/index.csv \
  --source exterior=data/interior_segmentation/exterior.csv \
  --source interior_details=data/interior_segmentation/details_closeup.csv \
  --out data/interior_segmentation/multidomain.csv --split 0.2 --seed 42
# 'auto=<csv>' derives per-row views from the dataset column instead of a fixed tag.
```

## Training knobs (all opt-in; default-off ⇒ single-domain behaviour unchanged)

Set in a YAML config or on the `train.py` CLI (config: [`config.py`](../config.py)):

| knob                   | default   | effect |
|------------------------|-----------|--------|
| `view_column`          | `view`    | CSV column holding the canonical view label. |
| `view_from_dataset`    | `true`    | when `view` column is absent, derive the view from the `dataset` column. |
| `balance_views`        | `false`   | per-view `WeightedRandomSampler` on the train set so every view is drawn equally often (no single view dominates the shared encoder). Non-DDP only. |
| `stratify_split`       | `false`   | when splitting a `csv_index`, hold out `val_split` **within each view** (so a small view isn't swallowed by a global shuffle). |
| `val_select_metric`    | `micro`   | `best.pth`/early-stop metric: `micro` (pooled `Contour_mIoU`) or `macro` (unweighted mean over views — the right target for balanced generalization). |

When the val set spans >1 view, validation additionally logs per-view scalars
(`Val/Contour_mIoU/<view>`, `Val/IoU/<view>`) and `Val/Contour_mIoU_macro`, and prints a per-view
line. Single-view runs skip all of this and behave exactly as before.

## Experiment matrix

See [`../TODO.md`](../TODO.md) for the live checklist. The architecture axis (what, if anything,
makes the decoder view-aware) is the open research question:

- **E1 — Joint encoder + per-view decoders vs 4 full specialists.** Does a shared frozen encoder
  with one decoder per view match or beat four independently-trained full models?
  Shared infra: `balance_views`, `stratify_split`, per-view metrics. Architecture: unchanged
  BiRefNet (one decoder), trained once per view on its own data (specialists) and once with a
  jointly-trained-then-frozen encoder (per-view decoders).
- **E2 — How the joint encoder is trained:** single shared decoder (conflicting labels) vs 4
  decoder heads from the start, before per-view decoder specialization.
- **E3 — Conditioning vs separate decoders:** one decoder conditioned on a view id (FiLM γ/β from
  a view embedding, or a view predicted from `x4`) vs per-view decoders. Architecture changes land
  in `models/birefnet.py` `Decoder` and thread a view id from `dataset.__getitem__`.

**E1 needs no model changes** — it is buildable on the Phase-0 infrastructure already in this
branch. E2/E3 require decoder-architecture work.

## Metrics

Primary: per-view `Val/Contour_mIoU` (boundary IoU, `contour_radius=4`). Report the macro mean for
overall generalization, plus per-view IoU/F1/MAE. For the label-conflict regions (windows/glass),
score a crop on those regions so a model that "cheats" one view's convention is penalized on the
other. Record params / export size / inference latency for the cost comparison (one shared encoder
+ N decoders vs N full models).

## What Phase 0 added (this branch, backward-compatible)

- `view_mapping.py` — canonical views + row→view resolution.
- `dataset.py` — reads the view per row; `self.domains`, `self.domain_counts`, `self.label_to_domain`;
  optional stratified-per-view split.
- `train.py` — optional per-view `WeightedRandomSampler`; per-view val metrics + macro selection;
  CLI/YAML knobs above.
- `config.py` — the knobs (all default-off).
- `tools/build_multidomain_csv.py` — merge per-view sources into one `view`-tagged index (+ split).

Every change is gated so existing single-domain configs produce byte-for-byte identical training.
