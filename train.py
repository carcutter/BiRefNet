import os
import sys
import math
import shutil
import datetime
from contextlib import nullcontext
import argparse

# Cap intra-op thread pools BEFORE numpy/torch/cv2 load. With N dataloader workers each worker
# otherwise spins up its own OpenBLAS/OMP/MKL thread pool (~#cores threads each), so N workers ×
# cores threads oversubscribe the CPUs and thrash — starving the GPU on data-heavy pipelines
# (decode + resize + augment per 1024px sample). One thread per lib lets the workers run in
# genuine parallel. setdefault ⇒ an explicit env override still wins.
for _thr_var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_thr_var, '1')

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
if tuple(map(int, torch.__version__.split('+')[0].split(".")[:3])) >= (2, 5, 0):
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def _preset_backbone_env():
    """The backbone (config.bb) drives channel counts that are read when each module builds its
    own Config() — including the model's, inside BiRefNet.__init__. Resolve the requested backbone
    from --bb / the --config YAML and export it as BIREFNET_BB *before* Config is imported below,
    so every Config() derives matching channels. CLI --bb wins over the YAML key. Mirrors the
    'set before import' approach in smoke_test.py."""
    argv = sys.argv[1:]
    def _flag(name):
        for i, a in enumerate(argv):
            if a == name and i + 1 < len(argv):
                return argv[i + 1]
            if a.startswith(name + '='):
                return a.split('=', 1)[1]
        return None
    # The multidecoder mode/views also change the model's architecture (per-view heads/decoders),
    # built inside BiRefNet.__init__ from its own Config(), so they must be exported the same way.
    _yaml = {}
    cfg_path = _flag('--config')
    if cfg_path and os.path.isfile(cfg_path):
        import yaml
        with open(cfg_path) as f:
            _yaml = yaml.safe_load(f) or {}

    bb = _flag('--bb') or _yaml.get('bb')
    if bb:
        os.environ['BIREFNET_BB'] = str(bb)

    md_mode = _flag('--multidecoder_mode') or _yaml.get('multidecoder_mode')
    if md_mode:
        os.environ['BIREFNET_MD_MODE'] = str(md_mode)
    md_views = _flag('--multidecoder_views')
    if md_views is None:
        yv = _yaml.get('multidecoder_views')
        md_views = ','.join(yv) if isinstance(yv, (list, tuple)) else yv
    if md_views:
        os.environ['BIREFNET_MD_VIEWS'] = str(md_views)


_preset_backbone_env()

from config import Config
from loss import PixLoss, ClsLoss
from dataset import MyData
from models.birefnet import BiRefNet
from utils import Logger, AverageMeter, set_seed, check_state_dict, save_tensor_img

from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

import cv2
cv2.setNumThreads(0)   # OpenCV threads off in the main proc; forked workers inherit this (see _worker_init).
from torch.distributed import init_process_group, destroy_process_group
from torchvision.utils import make_grid

from experiment_logger import ExperimentLogger, parse_backends
from yaml_config import parse_args_with_yaml, dump_resolved


# Metric + image-panel helpers live in metrics.py so train_refiner.py can reuse them
# without importing this module (whose body parses argv and builds a Config() on import).
from metrics import (
    _IMNET_MEAN, _IMNET_STD, _denormalize, _to_3ch, _overlay,
    _ring, _contour_miou, _binary_metrics,
)


def build_parser():
    p = argparse.ArgumentParser(
        description='BiRefNet training entry point.',
        epilog='Precedence: argparse defaults < --config yaml < CLI flags',
    )
    p.add_argument('--config', default=None, type=str,
                   help='Path to a YAML config. CLI flags override YAML values.')
    p.add_argument('--resume', default=None, type=str, help='path to latest checkpoint')
    p.add_argument('--epochs', default=120, type=int)
    p.add_argument('--ckpt_dir', default='runs/tmp',
                   help='Run dir for tb events, wandb logs, ckpts, resolved config.')
    p.add_argument('--dist', default=False, type=lambda x: x == 'True')
    p.add_argument('--use_accelerate', action='store_true',
                   help='`accelerate launch --multi_gpu train.py --use_accelerate`. Use accelerate for training, good for FP16/BF16/...')
    p.add_argument('--logger', default='both', type=str,
                   help='Experiment-logging backend(s): tensorboard | wandb | mlflow | both (tb+wandb) | '
                        "all (tb+wandb+mlflow) | none | comma-separated mix e.g. 'wandb,mlflow'.")
    p.add_argument('--contour_radius', default=2, type=int,
                   help='Ring half-width (px) used for the boundary mIoU metric. Scale up at higher input resolutions.')
    p.add_argument('--wandb_project', default='birefnet-interior', type=str)
    p.add_argument('--wandb_run_name', default=None, type=str,
                   help='W&B run name; defaults to the basename of --ckpt_dir.')
    p.add_argument('--wandb_entity', default='meero_rd', type=str,
                   help='W&B entity (team) the run is logged under.')
    p.add_argument('--smoke_test', default=0, type=int,
                   help='If > 0, cap train + val to this many batches per epoch and force --epochs=1. '
                        'Skips checkpoint pruning and any heavy artifacts.')
    p.add_argument('--csv_index', default=None, type=str,
                   help='CSV filename under config.csv_data_root used as the single source of pairs. '
                        'When set together with --val_split>0, train/val are an rng-based deterministic '
                        'split of this file. Overrides config.csv_index. Pass "" to disable.')
    p.add_argument('--val_split', default=None, type=float,
                   help='Fraction of --csv_index reserved for validation (e.g. 0.2 = 80/20). '
                        'Overrides config.val_split.')
    p.add_argument('--csv_split_seed', default=None, type=int,
                   help='Seed for the rng-based 80/20 split. Same seed + flipped is_train ⇒ disjoint '
                        'subsets. Overrides config.csv_split_seed.')
    p.add_argument('--train_csv', default=None, type=str,
                   help='Explicit train-split CSV (path, or filename under config.csv_data_root). '
                        'Used only when --csv_index is empty. Overrides config.train_csv.')
    p.add_argument('--val_csv', default=None, type=str,
                   help='Explicit val/test-split CSV (path, or filename under config.csv_data_root). '
                        'Used only when --csv_index is empty. Overrides config.val_csv.')
    p.add_argument('--input_size', default=None, type=str,
                   help='Override config.size. Accepts a single int (square, e.g. 512) or "H,W"/"HxW". '
                        'Each side must be divisible by 32.')
    p.add_argument('--batch_size', default=None, type=int,
                   help='Override config.batch_size. Re-scales lr by sqrt(new/old) to keep the '
                        'config.py batch-lr relationship.')
    p.add_argument('--bb', default=None, type=str,
                   help='Backbone override (e.g. swin_v1_l for the general-resolution checkpoint, '
                        'swin_v1_b for the DIS/interior ones). Must match the resume checkpoint\'s '
                        'architecture. Exported as BIREFNET_BB before Config is built.')
    p.add_argument('--num_workers', default=8, type=int,
                   help='DataLoader worker processes for the train/val loaders (capped at os.cpu_count()). '
                        'Overrides the batch-size-derived default. Smoke runs force 0.')
    p.add_argument('--prefetch_factor', default=4, type=int,
                   help='Batches each worker buffers ahead (DataLoader default is 2). Higher hides '
                        'per-sample decode/augment latency so the GPU is not left waiting. Ignored when '
                        'num_workers=0.')
    p.add_argument('--freeze_bb', default=False, type=lambda x: str(x).lower() == 'true',
                   help='Freeze the Swin/PVT encoder and train ONLY the decoder. Sets '
                        'requires_grad=False on all bb.* params (except refiner) before the optimizer '
                        'is built, so a shared encoder stays fixed across decoder-only fine-tunes. '
                        '(DINOv3 backbones already freeze via config.freeze_bb; Swin uses LayerNorm so '
                        'there are no encoder running-stats to worry about.)')
    p.add_argument('--early_stop_patience', default=0, type=int,
                   help='Early stop if Val/Contour_mIoU does not improve for this many consecutive '
                        'validations (0 = disabled). Requires validation to be enabled. The best '
                        'checkpoint is always saved to <ckpt_dir>/best.pth when the metric improves.')
    p.add_argument('--early_stop_min_delta', default=0.0, type=float,
                   help='Minimum Val/Contour_mIoU increase to count as an improvement for early stopping.')
    p.add_argument('--save_step', default=None, type=int,
                   help='Save a per-epoch checkpoint every N epochs (overrides config.save_step). '
                        'Combine with --save_last to control the cadence over the whole run.')
    p.add_argument('--save_last', default=None, type=int,
                   help='Only save per-epoch checkpoints within the last N epochs (overrides '
                        'config.save_last). Set >= total epochs to checkpoint across the entire run.')
    p.add_argument('--val_vis_num_samples', default=16, type=int,
                   help='How many validation samples to dump as input/pred/gt PNGs per validation '
                        '(the first N in val order). 0 disables. Only the LATEST validated epoch is '
                        'kept on disk (val_vis/epoch_<n>); prior epochs are removed. Metrics still '
                        'run on the full val set.')
    p.add_argument('--window_blob_loss', default=False, type=lambda x: str(x).lower() == 'true',
                   help='Upweight the BCE on FG (red/green) blobs isolated inside window (blue) regions. '
                        'The dataset emits a 0/1 weight map; PixLoss applies a weighted BCE there. '
                        'Detection params live in config.py (window_blob_*).')
    p.add_argument('--window_blob_loss_weight', default=5.0, type=float,
                   help='Multiplier k for the window-blob weighted BCE: flagged pixels count k× '
                        '(weight = 1 + (k-1)*map). Only used when --window_blob_loss is set.')
    p.add_argument('--mixed_precision', default=None, choices=['no', 'fp16', 'bf16', 'fp8'],
                   help='Override config.mixed_precision. In the manual (non-accelerate) path this '
                        'enables AMP autocast for the training forward (+ GradScaler for fp16); '
                        'validation already autocasts at this precision.')
    p.add_argument('--preproc_methods', default=None, type=str,
                   help='Comma-separated override of config.preproc_methods (train augs), e.g. '
                        '"flip,enhance,rotate,blur,letterbox". Overrides config.preproc_methods.')
    p.add_argument('--letterbox_fg', default=None, type=lambda x: str(x).lower() == 'true',
                   help='True => the letterbox aug paints FOREGROUND bars (random top/bottom or '
                        'left/right, black or white) instead of the default background bars.')
    p.add_argument('--letterbox_prob', default=None, type=float,
                   help='Probability the letterbox aug fires (default config.letterbox_prob=0.3).')
    p.add_argument('--crop_frac_area', default=None, type=lambda x: str(x).lower() == 'true',
                   help='True => the runtime wheel/random crop draws its size as a fraction of image '
                        'AREA (40-70%% => sqrt per side) instead of per-side. Needs wheel_boxes rows.')
    p.add_argument('--aspect_prob', default=None, type=float,
                   help="P of the 'aspect' aug (needs 'aspect' in preproc_methods). Default config 0.3.")
    p.add_argument('--aspect_range', default=None, type=str,
                   help="'lo,hi' crop width/height ratio range for the 'aspect' aug (default 0.5,2.0).")
    p.add_argument('--aspect_min_area', default=None, type=float,
                   help="Min kept area fraction for the 'aspect' aug (default 0.5).")
    p.add_argument('--jpeg_prob', default=None, type=float,
                   help="P of the 'jpeg' aug (needs 'jpeg' in preproc_methods). Default config 0.5.")
    p.add_argument('--jpeg_quality', default=None, type=str,
                   help="'lo,hi' JPEG quality range for the 'jpeg' aug (default 70,95).")
    # --- Multi-domain (multi-view) training ---
    p.add_argument('--balance_views', default=None, type=lambda x: str(x).lower() == 'true',
                   help='True => per-view WeightedRandomSampler on the train set so every view '
                        '(interior/exterior/details/360) is drawn equally often. Non-DDP only.')
    p.add_argument('--stratify_split', default=None, type=lambda x: str(x).lower() == 'true',
                   help='True => when splitting a csv_index, hold out val_split WITHIN each view '
                        '(stratified) instead of one global rng split.')
    p.add_argument('--val_select_metric', default=None, type=str, choices=['micro', 'macro'],
                   help="best.pth / early-stop metric: 'micro' (pooled Contour_mIoU, default) or "
                        "'macro' (unweighted mean of per-view Contour_mIoU).")
    p.add_argument('--view_column', default=None, type=str,
                   help='CSV column holding the canonical view label (default "view"). Falls back to '
                        'deriving the view from the legacy "dataset" column when this column is absent.')
    p.add_argument('--multidecoder_mode', default=None, type=str, choices=['single', 'heads', 'decoders'],
                   help="Per-view output stage: 'single' (baseline), 'heads' (N 1x1 output convs on a "
                        "shared decoder), 'decoders' (N full decoders, shared encoder).")
    p.add_argument('--multidecoder_views', default=None, type=str,
                   help='Comma-separated ordered view list for multidecoder routing, e.g. '
                        '"interior,interior_details,cubemap". Index = head/decoder index.')
    p.add_argument('--view_homogeneous_batches', default=None, type=lambda x: str(x).lower() == 'true',
                   help='True => each train batch holds a single view (balanced across views iff '
                        'balance_views). With multidecoder_mode=decoders only that view\'s decoder runs.')
    p.add_argument('--train_split_value', default=None, type=str,
                   help="Keep only train_csv rows whose `split` column equals this (e.g. 'train' for "
                        "pretraining.csv, which marks stage-1 train/val in one file).")
    p.add_argument('--val_split_value', default=None, type=str,
                   help="Keep only val_csv rows whose `split` column equals this (e.g. 'val').")
    p.add_argument('--finetune_last_epochs', default=None, type=int,
                   help='Override config.finetune_last_epochs (negative N: relaxed loss — BCE off, '
                        'IoU/MAE decaying — for the last N epochs). General task default -20.')
    p.add_argument('--relaxed_epochs_done', default=0, type=int,
                   help='Relaxed-loss epochs the --resume checkpoint already went through. The decay '
                        'compounds once per epoch in memory, so a resumed run re-applies it this many '
                        'times to continue from the same loss weights instead of restarting the decay.')
    p.add_argument('--lr', default=None, type=float,
                   help='Absolute learning rate; overrides config.lr (and its sqrt-batch scaling). '
                        'E.g. a small lr for a short full-finetune alignment after a frozen-encoder run.')
    p.add_argument('--start_epoch', default=None, type=int,
                   help='Force the starting epoch (overrides parsing epoch_N from the --resume '
                        'filename). Use when finetuning from a base checkpoint whose name has an epoch.')
    return p


args = parse_args_with_yaml(build_parser)

if args.smoke_test:
    args.epochs = 1

config = Config()
# CLI overrides for the CSV split (None ⇒ keep config defaults).
if args.csv_index is not None:
    config.csv_index = args.csv_index
if args.val_split is not None:
    config.val_split = args.val_split
if args.csv_split_seed is not None:
    config.csv_split_seed = args.csv_split_seed
if args.train_csv is not None:
    config.train_csv = args.train_csv
if args.val_csv is not None:
    config.val_csv = args.val_csv
if args.preproc_methods is not None:
    config.preproc_methods = [m.strip() for m in args.preproc_methods.split(',') if m.strip()]
if args.letterbox_fg is not None:
    config.letterbox_fg = args.letterbox_fg
if args.letterbox_prob is not None:
    config.letterbox_prob = args.letterbox_prob
if args.crop_frac_area is not None:
    config.crop_frac_area = args.crop_frac_area
def _pair(v, cast=float):
    if isinstance(v, (list, tuple)):
        return tuple(cast(x) for x in v)
    return tuple(cast(x) for x in str(v).replace(' ', '').split(','))
if args.aspect_prob is not None:
    config.aspect_prob = args.aspect_prob
if args.aspect_range is not None:
    config.aspect_range = _pair(args.aspect_range)
if args.aspect_min_area is not None:
    config.aspect_min_area = args.aspect_min_area
if args.jpeg_prob is not None:
    config.jpeg_prob = args.jpeg_prob
if args.jpeg_quality is not None:
    config.jpeg_quality = _pair(args.jpeg_quality, int)
if args.train_split_value is not None:
    config.train_split_value = args.train_split_value
if args.val_split_value is not None:
    config.val_split_value = args.val_split_value
if args.finetune_last_epochs is not None:
    config.finetune_last_epochs = args.finetune_last_epochs
if args.balance_views is not None:
    config.balance_views = args.balance_views
if args.stratify_split is not None:
    config.stratify_split = args.stratify_split
if args.val_select_metric is not None:
    config.val_select_metric = args.val_select_metric
if args.view_column is not None:
    config.view_column = args.view_column
if args.view_homogeneous_batches is not None:
    config.view_homogeneous_batches = args.view_homogeneous_batches
if args.multidecoder_mode is not None:
    config.multidecoder_mode = args.multidecoder_mode
if args.multidecoder_views is not None:
    config.multidecoder_views = [v.strip() for v in args.multidecoder_views.split(',') if v.strip()]
if args.input_size is not None:
    parts = [int(v) for v in str(args.input_size).lower().replace('x', ',').split(',') if v.strip()]
    if len(parts) == 1:
        h = w = parts[0]
    elif len(parts) == 2:
        h, w = parts
    else:
        raise SystemExit('--input_size must be "N" or "H,W", got: {}'.format(args.input_size))
    if h % 32 or w % 32:
        raise SystemExit('--input_size sides must be divisible by 32, got: {}x{}'.format(h, w))
    config.size = (h, w)
if args.batch_size is not None:
    if args.batch_size < 1:
        raise SystemExit('--batch_size must be >= 1, got: {}'.format(args.batch_size))
    # config.lr/num_workers are derived from batch_size in Config.__init__, so refresh both.
    # Scale lr by sqrt(new/old) to preserve config.py's sqrt-batch lr relationship without
    # re-stating the task/base-lr formula here.
    config.lr *= math.sqrt(args.batch_size / config.batch_size)
    config.num_workers = max(4, args.batch_size)
    config.batch_size = args.batch_size
if args.lr is not None:
    config.lr = args.lr
# Explicit --num_workers wins over the batch-size-derived value above (smoke still forces 0 below).
config.num_workers = args.num_workers
# Explicit --mixed_precision (CLI/YAML) overrides the config.py default (applies to both paths).
if args.mixed_precision is not None:
    config.mixed_precision = args.mixed_precision
# Checkpoint cadence overrides (smoke block below still forces save_last=epochs, save_step=1).
if args.save_step is not None:
    config.save_step = args.save_step
if args.save_last is not None:
    config.save_last = args.save_last
if args.smoke_test:
    # Smoke runs should validate the pipeline, not the slow paths.
    config.compile = False
    config.size = (512, 512)
    config.dynamic_size = None
    config.num_workers = 0
    config.load_all = False
    # Always save a ckpt at the (single) final epoch — defeats the train.sh-driven
    # save_last/save_step gating which would otherwise skip epoch 1.
    config.save_last = args.epochs
    config.save_step = 1

if args.use_accelerate:
    from accelerate import Accelerator, utils
    mixed_precision = config.mixed_precision
    kwargs_handlers = [
            utils.InitProcessGroupKwargs(backend="nccl", timeout=datetime.timedelta(seconds=3600*10)),
            utils.DistributedDataParallelKwargs(find_unused_parameters=False),
            utils.GradScalerKwargs(backoff_factor=0.5),
    ]
    if mixed_precision == 'fp8':
        kwargs_handlers.append(utils.AORecipeKwargs())
    accelerator = Accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=1,
        kwargs_handlers=kwargs_handlers,
    )
    accelerator.print(accelerator.state)
    accelerator.print('backbone:', config.bb, ', freeze_bb:', config.freeze_bb)
    args.dist = False

# DDP
to_be_distributed = args.dist
if to_be_distributed:
    init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=3600*10))
    device = int(os.environ["LOCAL_RANK"])
else:
    if args.use_accelerate:
        device = accelerator.local_process_index
    else:
        device = config.device

if config.rand_seed:
    set_seed(config.rand_seed + device)

epoch_st = 1
# make dir for ckpt
os.makedirs(args.ckpt_dir, exist_ok=True)

# Dump the resolved (defaults < yaml < CLI) config so the run is reproducible from artifacts.
dump_resolved(args, os.path.join(args.ckpt_dir, 'config.resolved.yaml'))

# Init log file
logger = Logger(os.path.join(args.ckpt_dir, "log.txt"))
logger_loss_idx = 1

# log model and optimizer params
# logger.info("Model details:"); logger.info(model)
# if args.use_accelerate and accelerator.mixed_precision != 'no':
#     config.compile = False
logger.info("datasets: load_all={}, compile={}.".format(config.load_all, config.compile))
logger.info("Other hyperparameters:"); logger.info(args)
print('batch size:', config.batch_size)

from dataset import custom_collate_fn

def _worker_init(worker_id):
    # Belt-and-suspenders alongside the env caps set at import: force single-threaded OpenCV inside
    # each forked worker so N workers can't collectively oversubscribe the CPUs and starve the GPU.
    try:
        cv2.setNumThreads(0)
    except Exception:
        pass


class ViewBatchSampler(torch.utils.data.Sampler):
    """Yields single-view batches: each batch picks one view, then draws batch_size samples of that
    view (walking a fresh shuffled permutation per view, refilled when exhausted). Views are picked
    uniformly when balanced=True (every view equally often), else in proportion to their size.
    With a multi-decoder model this means one decoder runs per step instead of all N."""

    def __init__(self, domains, batch_size, balanced=True, seed=0):
        self.batch_size = batch_size
        self.balanced = balanced
        self.seed = seed
        self.epoch = 0
        self.by_view = {}
        for i, d in enumerate(domains):
            self.by_view.setdefault(d, []).append(i)
        self.views = sorted(self.by_view)
        self.num_batches = len(domains) // batch_size

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        sizes = torch.tensor([len(self.by_view[v]) for v in self.views], dtype=torch.double)
        probs = torch.ones_like(sizes) if self.balanced else sizes
        picks = torch.multinomial(probs / probs.sum(), self.num_batches, replacement=True, generator=g)
        queues = {v: [] for v in self.views}
        for p in picks.tolist():
            v = self.views[p]
            batch = []
            while len(batch) < self.batch_size:
                if not queues[v]:
                    members = self.by_view[v]
                    queues[v] = [members[j] for j in torch.randperm(len(members), generator=g).tolist()]
                batch.append(queues[v].pop())
            yield batch


def prepare_dataloader(dataset: torch.utils.data.Dataset, batch_size: int, to_be_distributed=False, is_train=True):
    # Prepare dataloaders. Worker count tracks config.num_workers (capped at CPU cores) — NOT the
    # batch size, which would throttle small-batch / big-model runs (e.g. Swin-L @1024, bs=2) and
    # starve the GPU. persistent_workers keeps the pool alive across epochs when workers > 0.
    nw = min(config.num_workers, os.cpu_count() or config.num_workers)
    loader_kwargs = dict(
        dataset=dataset, batch_size=batch_size, num_workers=nw, pin_memory=True,
        drop_last=True, persistent_workers=nw > 0, worker_init_fn=_worker_init if nw > 0 else None,
        collate_fn=custom_collate_fn if is_train and config.dynamic_size else None,
    )
    if nw > 0:
        # Buffer more batches ahead per worker (default 2). Higher prefetch hides per-sample decode/
        # augment latency so the GPU finds a batch ready when it finishes a step. Only valid when nw>0.
        loader_kwargs['prefetch_factor'] = args.prefetch_factor
    if to_be_distributed:
        if is_train and getattr(config, 'balance_views', False):
            print('[sampler] balance_views is not supported under DDP; falling back to '
                  'DistributedSampler (plain shuffle).')
        return torch.utils.data.DataLoader(
            shuffle=False, sampler=DistributedSampler(dataset), **loader_kwargs
        )
    # View-homogeneous batches (train only, non-DDP): every batch is a single view, so a
    # multi-decoder model runs one decoder per step. Balanced across views iff balance_views.
    if is_train and getattr(config, 'view_homogeneous_batches', False) and len(getattr(dataset, 'domain_counts', {})) > 1:
        bsamp = ViewBatchSampler(dataset.domains, batch_size, balanced=getattr(config, 'balance_views', False),
                                 seed=getattr(config, 'csv_split_seed', 42))
        print('[sampler] view-homogeneous batches over {} views ({}): {}'.format(
            len(bsamp.views), 'balanced' if bsamp.balanced else 'proportional',
            ', '.join('{}={}'.format(v, len(bsamp.by_view[v])) for v in bsamp.views)))
        kw = {k: v for k, v in loader_kwargs.items() if k not in ('batch_size', 'drop_last')}
        return torch.utils.data.DataLoader(batch_sampler=bsamp, **kw)
    # Per-view balanced sampling (train only, non-DDP): draw every view equally often so a large
    # view (e.g. interior gold) does not dominate the shared encoder. Sample weight = 1/count[view].
    if is_train and getattr(config, 'balance_views', False) and len(getattr(dataset, 'domain_counts', {})) > 1:
        counts = dataset.domain_counts
        weights = torch.as_tensor([1.0 / counts[d] for d in dataset.domains], dtype=torch.double)
        sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)
        print('[sampler] balanced over {} views: {}'.format(
            len(counts), ', '.join('{}={}'.format(k, v) for k, v in sorted(counts.items()))))
        return torch.utils.data.DataLoader(shuffle=False, sampler=sampler, **loader_kwargs)
    return torch.utils.data.DataLoader(shuffle=is_train, sampler=None, **loader_kwargs)


def _resolve_csv(name):
    # Allow a CSV name to be either an already-valid path (absolute, or relative to the repo root,
    # e.g. data/processed/blob_crops.csv) or a bare filename living under config.csv_data_root.
    if name and (os.path.isabs(name) or os.path.isfile(name)):
        return name
    return os.path.join(config.csv_data_root, name)


def init_data_loaders(to_be_distributed):
    # Prepare datasets
    if config.use_csv_data:
        use_index_split = bool(getattr(config, 'csv_index', '')) and getattr(config, 'val_split', 0.0) > 0
        if use_index_split:
            index_csv = _resolve_csv(config.csv_index)
            train_dataset = MyData(
                datasets=None,
                data_size=None if config.dynamic_size else config.size,
                is_train=True,
                csv_path=index_csv,
                csv_image_root=config.csv_image_root,
                val_split=config.val_split,
                csv_split_seed=config.csv_split_seed,
                window_blob_loss=args.window_blob_loss,
            )
            train_source_str = '{} (rng split, seed={}, val={})'.format(
                index_csv, config.csv_split_seed, config.val_split)
        else:
            train_csv = _resolve_csv(config.train_csv)
            train_dataset = MyData(
                datasets=None,
                data_size=None if config.dynamic_size else config.size,
                is_train=True,
                csv_path=train_csv,
                csv_image_root=config.csv_image_root,
                window_blob_loss=args.window_blob_loss,
                split_value=config.train_split_value or None,
            )
            train_source_str = train_csv + (' [split={}]'.format(config.train_split_value)
                                             if config.train_split_value else '')
        train_loader = prepare_dataloader(train_dataset, config.batch_size, to_be_distributed=to_be_distributed, is_train=True)
        print(len(train_loader), "batches of train dataloader from {} have been created.".format(train_source_str))

        val_loader = None
        if config.val_every_n_epochs:
            if use_index_split:
                val_dataset = MyData(
                    datasets=None,
                    data_size=config.size,
                    is_train=False,
                    csv_path=_resolve_csv(config.csv_index),
                    csv_image_root=config.csv_image_root,
                    val_split=config.val_split,
                    csv_split_seed=config.csv_split_seed,
                    max_samples=config.val_num_samples,
                )
                val_source_str = '{} (rng split val slice)'.format(config.csv_index)
            elif config.val_csv:
                val_csv = _resolve_csv(config.val_csv)
                val_dataset = MyData(
                    datasets=None,
                    data_size=config.size,
                    is_train=False,
                    csv_path=val_csv,
                    csv_image_root=config.csv_image_root,
                    max_samples=config.val_num_samples,
                    split_value=config.val_split_value or None,
                )
                val_source_str = val_csv + (' [split={}]'.format(config.val_split_value)
                                            if config.val_split_value else '')
            else:
                val_dataset = None
            if val_dataset is not None:
                # Plain (un-distributed) loader: validation runs only on the main process.
                _val_nw = min(config.num_workers, os.cpu_count() or config.num_workers)
                val_loader = torch.utils.data.DataLoader(
                    dataset=val_dataset, batch_size=config.batch_size_valid,
                    num_workers=_val_nw, pin_memory=True, shuffle=False, drop_last=False,
                    persistent_workers=_val_nw > 0,
                )
                print(len(val_loader), "batches of val dataloader from {} have been created.".format(val_source_str))
        return train_loader, val_loader

    train_loader = prepare_dataloader(
        MyData(datasets=config.training_set, data_size=None if config.dynamic_size else config.size, is_train=True),
        config.batch_size, to_be_distributed=to_be_distributed, is_train=True
    )
    print(len(train_loader), "batches of train dataloader {} have been created.".format(config.training_set))
    return train_loader, None


def init_models_optimizers(epochs, to_be_distributed):
    # Init models
    if config.model == 'BiRefNet':
        model = BiRefNet(bb_pretrained=True and not os.path.isfile(str(args.resume)))
    else:
        print('Undefined model: {}.'.format(config.model))
        return None
    if args.resume:
        if os.path.isfile(args.resume):
            logger.info("=> loading checkpoint '{}'".format(args.resume))
            state_dict = torch.load(args.resume, map_location='cpu', weights_only=True)
            state_dict = check_state_dict(state_dict)
            if bool(getattr(config, 'multidecoder_views', [])) and getattr(config, 'multidecoder_mode', 'single') != 'single':
                # Broadcast the single pretrained decoder/head into every per-view decoder/head so all
                # views start identical. Returns (missing, unexpected); the per-view params are the
                # expected "missing" (they get filled by the broadcast) — report any OTHER missing.
                res = model.load_single_decoder_pretrained(state_dict)
                other_missing = [k for k in res.missing_keys
                                 if not (k.startswith('decoders.') or '.conv_out1_heads.' in k)]
                logger.info("=> multidecoder '{}' ({} views): broadcast pretrained decoder; "
                            "{} unexpected, {} non-routing missing keys".format(
                                config.multidecoder_mode, len(config.multidecoder_views),
                                len(res.unexpected_keys), len(other_missing)))
                if other_missing:
                    logger.info("   non-routing missing (first 8): {}".format(other_missing[:8]))
            else:
                model.load_state_dict(state_dict)
            global epoch_st
            # Smoke runs want to actually iterate, so ignore the resume file's epoch suffix —
            # otherwise range(epoch_st, args.epochs+1) is empty and the training loop never runs.
            # A non-"epoch_N" checkpoint name (e.g. the stock general weights) has no epoch to parse,
            # so we start from epoch 1.
            if not args.smoke_test:
                if args.start_epoch is not None:
                    epoch_st = args.start_epoch
                else:
                    try:
                        epoch_st = int(args.resume.rstrip('.pth').split('epoch_')[-1]) + 1
                    except ValueError:
                        epoch_st = 1
        else:
            logger.info("=> no checkpoint found at '{}'".format(args.resume))
    # Optionally freeze the encoder (decoder-only fine-tune). Must run BEFORE torch.compile / DDP
    # (which rename params with _orig_mod./module. prefixes) and BEFORE the optimizer is built
    # (train.py:417 selects requires_grad params). The model's own config.freeze_bb only auto-fires
    # for DINOv3; this makes the freeze explicit for Swin/PVT. Same key filter as models/birefnet.py.
    if args.freeze_bb:
        n_frozen = n_train = 0
        for name, p in model.named_parameters():
            if 'bb.' in name and 'refiner.' not in name:
                p.requires_grad = False
                n_frozen += p.numel()
            elif p.requires_grad:
                n_train += p.numel()
        logger.info('freeze_bb=True: froze encoder ({:.1f}M params); trainable decoder = {:.1f}M'.format(
            n_frozen / 1e6, n_train / 1e6))
    if not args.use_accelerate:
        if to_be_distributed:
            model = model.to(device)
            model = DDP(model, device_ids=[device])
        else:
            model = model.to(device)
    if config.compile:
        model = torch.compile(model, mode=['default', 'reduce-overhead', 'max-autotune'][0])
    if config.precisionHigh:
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    # cuDNN autotuner: with fixed-size inputs it benchmarks and caches the fastest conv algorithms
    # (notable speedup for the ASPP/deformable decoder). Only safe when input size is static.
    if not config.dynamic_size:
        torch.backends.cudnn.benchmark = True

    # Setting optimizer
    if config.optimizer == 'AdamW':
        optimizer = optim.AdamW(params=[p for p in model.parameters() if p.requires_grad], lr=config.lr, weight_decay=1e-2)
    elif config.optimizer == 'Adam':
        optimizer = optim.Adam(params=[p for p in model.parameters() if p.requires_grad], lr=config.lr, weight_decay=0)
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[lde if lde > 0 else epochs + lde + 1 for lde in config.lr_decay_epochs],
        gamma=config.lr_decay_rate
    )
    # logger.info("Optimizer details:"); logger.info(optimizer)

    return model, optimizer, lr_scheduler


class Trainer:
    def __init__(
        self, data_loaders, model_opt_lrsch,
    ):
        self.model, self.optimizer, self.lr_scheduler = model_opt_lrsch
        self.train_loader, self.val_loader = data_loaders
        if args.use_accelerate:
            self.train_loader, self.model, self.optimizer = accelerator.prepare(self.train_loader, self.model, self.optimizer)
        # Manual-path AMP: when not using accelerate, autocast the training forward at
        # config.mixed_precision. fp16 additionally needs a GradScaler (bf16 has enough range).
        # (accelerate handles its own autocast/scaler, so this stays inert in that path.)
        self._amp_dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(config.mixed_precision)
        self._use_amp = (not args.use_accelerate) and (self._amp_dtype is not None)
        self.scaler = torch.amp.GradScaler('cuda', enabled=(self._use_amp and self._amp_dtype is torch.float16))
        if self._use_amp:
            logger.info('manual-path AMP enabled: dtype={}, grad_scaler={}'.format(
                config.mixed_precision, self.scaler.is_enabled()))
        if config.out_ref:
            self.criterion_gdt = nn.BCELoss()

        # Setting Losses
        self.pix_loss = PixLoss()
        self.cls_loss = ClsLoss()

        # Image-denorm constants for validation visualization (ImageNet mean/std used in dataset.py).
        self._imnet_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self._imnet_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        # Experiment logger (main process only). TB events live under ckpts/<RUN>/tb/.
        self.exp_logger = None
        if self._is_main_process():
            tb_dir = os.path.join(args.ckpt_dir, 'tb')
            backends = parse_backends(args.logger)
            run_name = args.wandb_run_name or os.path.basename(os.path.normpath(args.ckpt_dir))
            self.exp_logger = ExperimentLogger(
                backends=backends,
                run_dir=tb_dir,
                project=args.wandb_project,
                entity=args.wandb_entity if hasattr(args, 'wandb_entity') else 'meero_rd',
                run_name=run_name,
                config={
                    'epochs': args.epochs, 'batch_size': config.batch_size, 'lr': config.lr,
                    'bb': config.bb, 'task': config.task, 'size': list(config.size),
                    'mixed_precision': config.mixed_precision, 'compile': config.compile,
                    'val_split': getattr(config, 'val_split', 0.0),
                    'csv_split_seed': getattr(config, 'csv_split_seed', 42),
                    'logger': args.logger,
                    'smoke_test': args.smoke_test,
                },
            )
            if backends:
                logger.info('experiment logging backends={}  tb_dir={}'.format(sorted(backends), tb_dir))
            else:
                logger.info('experiment logging disabled (--logger none)')
        self.global_step = 0

        # Others
        self.loss_log = AverageMeter()

    def _is_main_process(self):
        if args.use_accelerate:
            return accelerator.is_main_process
        if to_be_distributed:
            return int(os.environ.get("LOCAL_RANK", "0")) == 0
        return True

    def _unwrap_model(self):
        if args.use_accelerate:
            return accelerator.unwrap_model(self.model)
        if to_be_distributed:
            return self.model.module
        return self.model

    @torch.no_grad()
    def validate(self, epoch):
        if self.val_loader is None or not config.val_every_n_epochs:
            return
        if epoch % config.val_every_n_epochs != 0:
            return
        if not self._is_main_process():
            return

        model = self._unwrap_model()
        was_training = model.training
        model.eval()

        # Keep only the LATEST validated epoch's visualizations: wipe the whole val_vis tree
        # (train.py owns it — it holds nothing but these epoch dirs) before writing this epoch's.
        n_vis = max(0, int(args.val_vis_num_samples))
        vis_root = os.path.join(args.ckpt_dir, 'val_vis')
        if os.path.isdir(vis_root):
            shutil.rmtree(vis_root, ignore_errors=True)
        vis_dir = os.path.join(vis_root, 'epoch_{}'.format(epoch))
        os.makedirs(vis_dir, exist_ok=True)
        logger.info('Validation @ epoch {}: writing up to {} sample viz to {} (latest epoch only)'.format(
            epoch, n_vis, vis_dir))

        mixed_precision = config.mixed_precision
        if mixed_precision == 'fp16':
            val_autocast = torch.amp.autocast(device_type='cuda', dtype=torch.float16)
        elif mixed_precision == 'bf16':
            val_autocast = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)
        else:
            val_autocast = nullcontext()

        val_device = next(model.parameters()).device
        sample_idx = 0
        agg = {'iou': 0.0, 'f1': 0.0, 'mae': 0.0, 'contour_miou': 0.0, 'loss': 0.0, 'count': 0}
        # Per-view (multi-domain) metric breakdown. Only computed when the val set spans >1 view,
        # so single-domain runs pay nothing and behave exactly as before.
        label_to_domain = getattr(self.val_loader.dataset, 'label_to_domain', {})
        multi_view = len(getattr(self.val_loader.dataset, 'domain_counts', {})) > 1
        _md_views = list(getattr(config, 'multidecoder_views', []))   # for per-view routing in eval
        per_view = {}    # view -> {'iou','f1','mae','contour_miou','count'}
        first_batch_tb = None    # cache the first val batch's tensors for TB image panel
        for batch_idx, batch in enumerate(self.val_loader):
            if args.smoke_test and batch_idx >= args.smoke_test:
                break
            inputs = batch[0].to(val_device, non_blocking=True)
            gts = batch[1]
            label_paths = batch[2]
            val_view_ids = None
            if _md_views:
                v2i = {v: i for i, v in enumerate(_md_views)}
                val_view_ids = torch.tensor(
                    [v2i.get(label_to_domain.get(lp, ''), 0) for lp in label_paths],
                    dtype=torch.long, device=val_device)
            with val_autocast:
                preds = model(inputs, view_ids=val_view_ids)
            if isinstance(preds, (list, tuple)):
                preds = preds[-1]
            preds_logits = preds.to(torch.float32)
            preds = preds_logits.sigmoid()

            # Main-loss-only val loss: PixLoss on the final prediction only (no gdt, no cls,
            # no multi-scale supervision). Comparable to Train/loss without aux terms.
            gts_dev = gts.to(val_device, non_blocking=True).float().clamp(0, 1)
            main_loss, _ = self.pix_loss([preds_logits], gts_dev, pix_loss_lambda=1.0)
            agg['loss'] += float(main_loss.item()) * inputs.shape[0]

            inputs_denorm = (inputs.detach().float().cpu() * self._imnet_std + self._imnet_mean).clamp(0, 1)
            preds_cpu = preds.detach().cpu()
            gts_cpu = gts.detach().float().cpu()

            # Metrics on this batch (binary mask vs probability).
            m = _binary_metrics(preds_cpu, gts_cpu, contour_radius=args.contour_radius)
            bs = inputs.shape[0]
            agg['iou'] += m['iou'] * bs
            agg['f1'] += m['f1'] * bs
            agg['mae'] += m['mae'] * bs
            agg['contour_miou'] += m['contour_miou'] * bs
            agg['count'] += bs

            # Per-view: metrics on single-sample slices, bucketed by the sample's view.
            if multi_view:
                for i in range(bs):
                    dom = label_to_domain.get(label_paths[i], 'unknown')
                    mi = _binary_metrics(preds_cpu[i:i+1], gts_cpu[i:i+1], contour_radius=args.contour_radius)
                    d = per_view.setdefault(dom, {'iou': 0.0, 'f1': 0.0, 'mae': 0.0, 'contour_miou': 0.0, 'count': 0})
                    d['iou'] += mi['iou']; d['f1'] += mi['f1']; d['mae'] += mi['mae']
                    d['contour_miou'] += mi['contour_miou']; d['count'] += 1

            if first_batch_tb is None:
                first_batch_tb = (inputs_denorm.clone(), preds_cpu.clone(), gts_cpu.clone())

            # Only dump the first n_vis samples (val order is deterministic — shuffle=False — so the
            # saved subset is the same images every epoch, good for side-by-side visual comparison).
            for i in range(inputs.shape[0]):
                if sample_idx >= n_vis:
                    break
                stem = os.path.splitext(os.path.basename(label_paths[i]))[0]
                tag = '{:03d}_{}'.format(sample_idx, stem)
                save_tensor_img(inputs_denorm[i:i+1], os.path.join(vis_dir, '{}_input.png'.format(tag)))
                save_tensor_img(preds_cpu[i:i+1], os.path.join(vis_dir, '{}_pred.png'.format(tag)))
                save_tensor_img(gts_cpu[i:i+1], os.path.join(vis_dir, '{}_gt.png'.format(tag)))
                sample_idx += 1

        n = agg['count']
        contour_miou = (agg['contour_miou'] / n) if n > 0 else None    # micro (pooled over all samples)

        # Per-view means + macro (unweighted mean of per-view Contour_mIoU). Macro treats every view
        # equally regardless of how many samples it has — the right target when generalizing across
        # domains. Only populated for multi-view val sets.
        per_view_mean = {}
        for dom, d in per_view.items():
            c = d['count']
            if c:
                per_view_mean[dom] = {k: d[k] / c for k in ('iou', 'f1', 'mae', 'contour_miou')}
        macro_contour_miou = (sum(v['contour_miou'] for v in per_view_mean.values()) / len(per_view_mean)
                              if per_view_mean else None)

        # Always surface the val metrics in the log (needed for early stopping even with --logger none).
        if n > 0:
            logger.info('Val @ epoch {}: loss={:.4f}  IoU={:.4f}  F1={:.4f}  MAE={:.4f}  Contour_mIoU={:.4f}  (n={})'.format(
                epoch, agg['loss'] / n, agg['iou'] / n, agg['f1'] / n, agg['mae'] / n, contour_miou, n))
        if per_view_mean:
            logger.info('Val @ epoch {} per-view Contour_mIoU: {} | macro={:.4f}'.format(
                epoch, ', '.join('{}={:.4f} (n={})'.format(k, per_view_mean[k]['contour_miou'], per_view[k]['count'])
                                 for k in sorted(per_view_mean)), macro_contour_miou))

        # TensorBoard: epoch-level val scalars + image panel.
        if self.exp_logger is not None and n > 0:
            self.exp_logger.add_scalar('Val/loss', agg['loss'] / n, epoch, axis='epoch')
            self.exp_logger.add_scalar('Val/IoU', agg['iou'] / n, epoch, axis='epoch')
            self.exp_logger.add_scalar('Val/F1', agg['f1'] / n, epoch, axis='epoch')
            self.exp_logger.add_scalar('Val/MAE', agg['mae'] / n, epoch, axis='epoch')
            self.exp_logger.add_scalar('Val/Contour_mIoU', contour_miou, epoch, axis='epoch')
            if macro_contour_miou is not None:
                self.exp_logger.add_scalar('Val/Contour_mIoU_macro', macro_contour_miou, epoch, axis='epoch')
                for dom in sorted(per_view_mean):
                    self.exp_logger.add_scalar('Val/Contour_mIoU/{}'.format(dom),
                                               per_view_mean[dom]['contour_miou'], epoch, axis='epoch')
                    self.exp_logger.add_scalar('Val/IoU/{}'.format(dom),
                                               per_view_mean[dom]['iou'], epoch, axis='epoch')
            if first_batch_tb is not None:
                img, pred, gt = first_batch_tb
                n_show = min(4, img.shape[0])
                pred3 = _to_3ch(pred[:n_show])
                gt3 = _to_3ch(gt[:n_show])
                panel = torch.cat([img[:n_show], gt3, pred3], dim=3)    # [img | gt | pred]
                grid = make_grid(panel, nrow=1, padding=4)
                self.exp_logger.add_image('Val/predictions', grid, epoch, axis='epoch')

        if was_training:
            model.train()
        # best.pth / early-stop selection metric: 'macro' (mean over views, for multi-domain
        # generalization) when available, else 'micro' (pooled — the historical behaviour).
        select = getattr(config, 'val_select_metric', 'micro')
        if select == 'macro' and macro_contour_miou is not None:
            return macro_contour_miou
        return contour_miou    # higher = better; used for early stopping in main()

    def _train_batch(self, batch):
        # Multi-decoder/head: the dataset appends a per-sample view id as the LAST element. Split it
        # off first so the rest of the batch keeps its usual layout (…, weight_map?).
        view_ids = None
        if bool(getattr(config, 'multidecoder_views', [])):
            view_ids = batch[-1]
            batch = batch[:-1]
        if args.use_accelerate:
            inputs = batch[0]#.to(device)
            gts = batch[1]#.to(device)
            class_labels = batch[2]#.to(device)
            weight_map = batch[3] if len(batch) > 3 else None   # window-blob loss weight map
        else:
            # non_blocking=True + pinned host memory ⇒ async H2D copy overlaps with compute.
            inputs = batch[0].to(device, non_blocking=True)
            gts = batch[1].to(device, non_blocking=True)
            class_labels = batch[2].to(device, non_blocking=True)
            weight_map = batch[3].to(device, non_blocking=True) if len(batch) > 3 else None
        if view_ids is not None:
            view_ids = view_ids.to(device, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=True)   # None grads: cheaper + slightly faster than zeroing
        # Autocast the model FORWARD only. BCE / BCELoss (PixLoss + the out_ref gdt loss) are unsafe
        # under fp16 autocast, so we compute every loss in fp32 below, upcasting the predictions.
        amp_ctx = torch.amp.autocast(device_type='cuda', dtype=self._amp_dtype) if self._use_amp else nullcontext()
        with amp_ctx:
            scaled_preds, class_preds_lst = self.model(inputs, view_ids=view_ids)
        if config.out_ref:
            (outs_gdt_pred, outs_gdt_label), scaled_preds = scaled_preds
            for _idx, (_gdt_pred, _gdt_label) in enumerate(zip(outs_gdt_pred, outs_gdt_label)):
                _gdt_pred = nn.functional.interpolate(_gdt_pred.float(), size=_gdt_label.shape[2:], mode='bilinear', align_corners=True).sigmoid()
                _gdt_label = _gdt_label.float().sigmoid()
                loss_gdt = self.criterion_gdt(_gdt_pred, _gdt_label) if _idx == 0 else self.criterion_gdt(_gdt_pred, _gdt_label) + loss_gdt
            # self.loss_dict['loss_gdt'] = loss_gdt.item()
        # Upcast side-map predictions to fp32 for the (BCE-containing) pixel loss.
        scaled_preds = [p.float() for p in scaled_preds]
        if None in class_preds_lst:
            loss_cls = 0.
        else:
            loss_cls = self.cls_loss(class_preds_lst, class_labels)
            self.loss_dict['loss_cls'] = loss_cls.item()

        # Loss
        loss_pix, loss_dict_pix = self.pix_loss(
            scaled_preds, torch.clamp(gts, 0, 1), pix_loss_lambda=1.0,
            weight_map=weight_map, weight_k=args.window_blob_loss_weight)
        self.loss_dict.update(loss_dict_pix)
        self.loss_dict['loss_pix'] = loss_pix.item()
        # since there may be several losses for sal, the lambdas for them (lambdas_pix) are inside the loss.py
        loss = loss_pix + loss_cls
        if config.out_ref:
            loss = loss + loss_gdt * 1.0

        self.loss_log.update(loss.item(), inputs.size(0))
        # TensorBoard: per-step scalars (main process only).
        if self.exp_logger is not None:
            self.exp_logger.add_scalar('Train/loss', loss.item(), self.global_step)
            for k, v in self.loss_dict.items():
                self.exp_logger.add_scalar('Train/{}'.format(k), v, self.global_step)
            if config.out_ref:
                self.exp_logger.add_scalar('Train/loss_gdt', loss_gdt.item(), self.global_step)
        self.global_step += 1
        if args.use_accelerate:
            loss = loss / accelerator.gradient_accumulation_steps
            accelerator.backward(loss)
            self.optimizer.step()
        elif self.scaler.is_enabled():
            # fp16 AMP: scale the loss to avoid gradient underflow, then unscale+step+update.
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # fp32 or bf16 (bf16 autocast needs no scaler).
            loss.backward()
            self.optimizer.step()

    def relax_loss(self):
        # One epoch of the relaxed-loss decay (compounds: called once per relaxed epoch).
        if config.task == 'Matting':
            self.pix_loss.lambdas_pix_last['mae'] *= 1
            self.pix_loss.lambdas_pix_last['mse'] *= 0.9
            self.pix_loss.lambdas_pix_last['ssim'] *= 0.9
        else:
            self.pix_loss.lambdas_pix_last['bce'] *= 0
            self.pix_loss.lambdas_pix_last['ssim'] *= 1
            self.pix_loss.lambdas_pix_last['iou'] *= 0.5
            self.pix_loss.lambdas_pix_last['mae'] *= 0.9

    def train_epoch(self, epoch):
        global logger_loss_idx
        self.model.train()
        self.loss_dict = {}
        if epoch > args.epochs + config.finetune_last_epochs:
            self.relax_loss()

        self.loss_log.reset()
        for batch_idx, batch in enumerate(self.train_loader):
            if args.smoke_test and batch_idx >= args.smoke_test:
                break
            # with nullcontext if not args.use_accelerate or accelerator.gradient_accumulation_steps <= 1 else accelerator.accumulate(self.model):
            # TensorBoard: log the (post-augmentation) input batch once per epoch.
            if batch_idx == 0 and self.exp_logger is not None:
                self._log_augmented_batch_to_tb(batch, epoch)
            self._train_batch(batch)
            # Logger
            if (epoch < 2 and batch_idx < 100 and batch_idx % 20 == 0) or batch_idx % max(100, len(self.train_loader) / 100 // 100 * 100) == 0:
                info_progress = f'Epoch[{epoch}/{args.epochs}] Iter[{batch_idx}/{len(self.train_loader)}].'
                info_loss = 'Training Losses:'
                for loss_name, loss_value in self.loss_dict.items():
                    info_loss += f' {loss_name}: {loss_value:.5g} |'
                logger.info(' '.join((info_progress, info_loss)))
        info_loss = f'@==Final== Epoch[{epoch}/{args.epochs}]  Training Loss: {self.loss_log.avg:.5g}  '
        logger.info(info_loss)

        # TensorBoard: per-epoch summary scalars.
        if self.exp_logger is not None:
            self.exp_logger.add_scalar('Train/loss_epoch_avg', self.loss_log.avg, epoch, axis='epoch')
            for pg in self.optimizer.param_groups:
                self.exp_logger.add_scalar('Optim/lr', pg['lr'], epoch, axis='epoch')
                break

        self.lr_scheduler.step()
        return self.loss_log.avg

    def _log_augmented_batch_to_tb(self, batch, epoch, n=4):
        """Log a denormalized [img | gt | overlay] panel to TensorBoard."""
        try:
            inputs = batch[0][:n].detach()
            gts = batch[1][:n].detach()
        except Exception:
            return
        img = _denormalize(inputs)
        gt3 = _to_3ch(gts)
        ovl = _overlay(img, gts.float().cpu())
        # Each sample becomes a horizontal triple [img | gt | overlay].
        panel = torch.cat([img, gt3, ovl], dim=3)
        grid = make_grid(panel, nrow=1, padding=4)
        self.exp_logger.add_image('Inputs/augmented', grid, epoch, axis='epoch')


def main():

    trainer = Trainer(
        data_loaders=init_data_loaders(to_be_distributed),
        model_opt_lrsch=init_models_optimizers(args.epochs, to_be_distributed)
    )
    for _ in range(args.relaxed_epochs_done):
        trainer.relax_loss()
    if args.relaxed_epochs_done:
        logger.info('Resumed relaxed-loss decay after {} epochs: lambdas_pix_last={}'.format(
            args.relaxed_epochs_done, trainer.pix_loss.lambdas_pix_last))

    def _state_dict():
        if args.use_accelerate:
            return trainer.model.state_dict()
        return trainer.model.module.state_dict() if to_be_distributed else trainer.model.state_dict()

    best_miou = float('-inf')
    best_epoch = None
    epochs_since_improve = 0
    for epoch in range(epoch_st, args.epochs+1):
        train_loss = trainer.train_epoch(epoch)
        val_miou = trainer.validate(epoch)
        # Save checkpoint
        if epoch >= args.epochs - config.save_last and epoch % config.save_step == 0:
            torch.save(_state_dict(), os.path.join(args.ckpt_dir, 'epoch_{}.pth'.format(epoch)))

        # Early stopping on Val/Contour_mIoU (higher = better). Only on the main process, and only
        # on epochs where validation actually ran (val_miou is None otherwise). Always keep best.pth.
        if val_miou is not None and trainer._is_main_process():
            if val_miou > best_miou + args.early_stop_min_delta:
                best_miou, best_epoch, epochs_since_improve = val_miou, epoch, 0
                torch.save(_state_dict(), os.path.join(args.ckpt_dir, 'best.pth'))
                logger.info('New best Val/Contour_mIoU={:.4f} @ epoch {} -> saved best.pth'.format(best_miou, epoch))
            else:
                epochs_since_improve += 1
                if args.early_stop_patience and epochs_since_improve >= args.early_stop_patience:
                    logger.info('Early stopping at epoch {}: Val/Contour_mIoU has not improved for {} '
                                'validations (best={:.4f} @ epoch {}).'.format(
                                    epoch, epochs_since_improve, best_miou, best_epoch))
                    break
    if best_epoch is not None:
        logger.info('Training done. Best Val/Contour_mIoU={:.4f} @ epoch {} (best.pth).'.format(best_miou, best_epoch))
    if trainer.exp_logger is not None:
        trainer.exp_logger.close()
    if to_be_distributed:
        destroy_process_group()


if __name__ == '__main__':
    main()
