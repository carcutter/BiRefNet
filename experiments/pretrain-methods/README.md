# pretrain-methods

Pretraining-method comparison (1 shared decoder vs 3× 1×1 heads vs 3 full decoders, full finetune
on interior + interior_details + cubemap). Write-up and results: [`docs/PRETRAIN_METHODS.md`](../../docs/PRETRAIN_METHODS.md).

## Data (`data/`)

| file | role |
|---|---|
| `pretrain_method_3cat_train.csv` | train split (13,280 rows) — `configs/pretrain-method-*.yaml`, `configs/frozen-enc-*.yaml` |
| `pretrain_method_3cat_test.csv` | val split (1,477 rows) — same configs + `tools/eval_views.py` |
| `pretrain_method_3cat.csv` | train + val combined |
| `ft_decoder_cubemap_newdata.csv` | cubemap source list, input to the builder only |

The same split is reused by [`../frozen-encoder-three-decoders/`](../frozen-encoder-three-decoders/).

Rebuild with `uv run python tools/build_pretrain_method_csv.py --present-only` (seed 42, 90/10,
cubemap split pano-level). Image/mask paths are absolute.
