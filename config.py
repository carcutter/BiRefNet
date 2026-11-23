import os
import math


class Config():
    def __init__(self) -> None:
        # Main active settings
        self.batch_size = 2                                     # 2 to fit a half-full L40S at 1024px (and >1 so BatchNorm exists for the resumed ckpt). Raise on bigger/freer GPUs.
        self.compile = True                                     # 1. PyTorch<=2.0.1 has an inherent CPU memory leak problem; 2.0.1<PyTorch<2.5.0 cannot successfully compile.
        self.mixed_precision = ['no', 'fp16', 'bf16', 'fp8'][2] # 2. FP8 doesn't show acceleration in the torch.compile mode.
        self.SDPA_enabled = True                                # H200x1 + compile==True.  None: 43GB + 14s, math: 43GB + 15s, mem_eff: 35GB + 15s.
                                                                # H200x1 + compile==False. None: 54GB + 25s, math: 51GB + 26s, mem_eff: 40GB + 25s.

        # PATH settings
        # Make up your file system as: SYS_HOME_DIR/codes/dis/BiRefNet, SYS_HOME_DIR/datasets/dis/xx, SYS_HOME_DIR/weights/xx
        self.sys_home_dir = [os.path.expanduser('~'), '/workspace'][1]   # Default, custom
        self.data_root_dir = os.path.join(self.sys_home_dir, 'datasets/dis')

        # CSV-based data loading (interior-segmentation project layout).
        # When use_csv_data is True, MyData reads (image_path, mask_path) pairs from a CSV.
        #   csv_data_root: directory containing train_csv / val_csv files
        #   csv_image_root: directory the in-CSV paths resolve against (defaults to csv_data_root
        #                   when None). Split because CSVs are versioned with the index but the
        #                   bulk images live under a symlinked `data_link/` -> full dataset.
        _here = os.path.dirname(os.path.abspath(__file__))
        self.use_csv_data = True
        self.csv_data_root = os.path.join(_here, 'data', 'interior_segmentation')
        self.csv_image_root = os.path.join(_here, 'data_link')
        self.train_csv = 'train.csv'
        self.val_csv = 'test_smoke.csv'
        # When set, MyData reads this single CSV and produces train/val slices at
        # construction time. Takes precedence over train_csv/val_csv when val_split > 0.
        self.csv_index = ''             # e.g. 'index.csv' to use rng-based split
        self.train_split_value = ''     # keep only train_csv rows with split==this (e.g. pretraining.csv)
        self.val_split_value = ''       # keep only val_csv rows with split==this
        self.val_split = 0.2            # ignored unless csv_index is set
        self.csv_split_seed = 42        # rng seed for the 80/20 split
        self.val_every_n_epochs = 1     # 0 disables validation
        self.val_num_samples = 0        # 0 means all rows in val_csv
        # GT masks are color-coded class maps (R/G/B/black). For binary segmentation,
        # collapse them into a single foreground/background mask.
        #   'none':   load mask as a grayscale image (luminance becomes mask). Original behaviour.
        #   'nonbg':  any pixel not in mask_bg_colors becomes foreground (union of all classes).
        #   'colors': only pixels matching one of mask_fg_colors become foreground.
        #   'auto':   per-mask — coloured masks use the mask_fg_colors (red/green) rule; pure
        #             black&white masks use white=foreground. For datasets that mix both conventions.
        self.mask_color_to_binary = 'auto'
        self.mask_bg_colors = ((0, 0, 0), (0, 0, 255))      # used when mode == 'nonbg': black + blue are bg
        self.mask_fg_colors = ((255, 0, 0), (0, 255, 0))    # used when mode == 'colors': red + green are fg

        # --- Window-blob loss ---------------------------------------------------------------
        # Upweight the BCE on foreground (red/green) connected components that sit ISOLATED
        # inside a window (blue) region — i.e. a FG blob whose surrounding ring is mostly window.
        # These are small interior objects seen within a window that the model tends to drop.
        # The dataset emits a 0/1 weight map flagging those blobs; PixLoss then uses a weighted
        # BCE  weight = 1 + (k-1)*map  (so flagged pixels count k× — k = window_blob_loss_weight).
        # OFF by default; enabled per-run via train.py --window_blob_loss (these are detection
        # params, read by MyData; the multiplier k is passed straight to PixLoss from the CLI).
        self.window_blob_window_colors = ((0, 0, 255),)    # 'window' colors (blue)
        self.window_blob_ring_radius = 12                  # px ring around a FG blob tested for window
        self.window_blob_window_frac = 0.5                 # ring must be >= this fraction window to qualify
        self.window_blob_max_area_frac = 0.2               # ignore FG comps larger than this frac of the image
        self.window_blob_min_area = 64                     # ignore FG comps smaller than this many px (noise)

        # TASK settings
        self.task = ['DIS5K', 'COD', 'HRSOD', 'General', 'General-2K', 'Matting'][3]
        self.testsets = {
            # Benchmarks
            'DIS5K': ','.join(['DIS-VD', 'DIS-TE1', 'DIS-TE2', 'DIS-TE3', 'DIS-TE4'][:1]),
            'COD': ','.join(['CHAMELEON', 'NC4K', 'TE-CAMO', 'TE-COD10K']),
            'HRSOD': ','.join(['DAVIS-S', 'TE-HRSOD', 'TE-UHRSD', 'DUT-OMRON', 'TE-DUTS']),
            # Practical use
            'General': ','.join(['DIS-VD', 'TE-P3M-500-NP']),
            'General-2K': ','.join(['DIS-VD', 'TE-P3M-500-NP']),
            'Matting': ','.join(['TE-P3M-500-NP', 'TE-AM-2k']),
        }[self.task]
        datasets_all = '+'.join([ds for ds in (os.listdir(os.path.join(self.data_root_dir, self.task)) if os.path.isdir(os.path.join(self.data_root_dir, self.task)) else []) if ds not in self.testsets.split(',')])
        self.training_set = {
            'DIS5K': ['DIS-TR', 'DIS-TR+DIS-TE1+DIS-TE2+DIS-TE3+DIS-TE4'][0],
            'COD': 'TR-COD10K+TR-CAMO',
            'HRSOD': ['TR-DUTS', 'TR-HRSOD', 'TR-UHRSD', 'TR-DUTS+TR-HRSOD', 'TR-DUTS+TR-UHRSD', 'TR-HRSOD+TR-UHRSD', 'TR-DUTS+TR-HRSOD+TR-UHRSD'][5],
            'General': datasets_all,
            'General-2K': datasets_all,
            'Matting': datasets_all,
        }[self.task]

        # Data settings
        self.size = (1024, 1024) if self.task not in ['General-2K'] else (2560, 1440)   # wid, hei. Can be overwritten by dynamic_size in training.
        self.dynamic_size = [None, ((512-256, 2048+256), (512-256, 2048+256))][0]    # wid, hei. It might cause errors in using compile.
        self.background_color_synthesis = False             # whether to use pure bg color to replace the original backgrounds.

        # Faster-Training settings
        self.precisionHigh = True
        self.load_all = False and self.dynamic_size is None     # Turn it on/off by your case. It may consume a lot of CPU memory. And for multi-GPU (N), it would cost N times the CPU memory to load the data.
                                                                #   Machines with > 70GB CPU memory can run the whole training on DIS5K with default setting.
                                                                # 2. Higher PyTorch version may fix it: https://github.com/pytorch/pytorch/issues/119607.
                                                                # 3. But compile in 2.0.1 < Pytorch < 2.5.0 seems to bring no acceleration for training.

        # MODEL settings
        self.ms_supervision = True
        self.out_ref = self.ms_supervision and True
        self.dec_ipt = True
        self.dec_ipt_split = True
        self.cxt_num = [0, 3][1]    # multi-scale skip connections from encoder
        self.mul_scl_ipt = ['', 'add', 'cat'][2]
        self.dec_att = ['', 'ASPP', 'ASPPDeformable'][2]
        self.squeeze_block = ['', 'BasicDecBlk_x1', 'ResBlk_x4', 'ASPP_x3', 'ASPPDeformable_x3'][1]
        self.dec_blk = ['BasicDecBlk', 'ResBlk'][0]

        # TRAINING settings
        self.finetune_last_epochs = [
            0,
            {
                'DIS5K': -40,
                'COD': -20,
                'HRSOD': -20,
                'General': -20,
                'General-2K': -20,
                'Matting': -10,
            }[self.task]
        ][1]    # choose 0 to skip
        self.lr = (1e-4 if 'DIS5K' in self.task else 1e-5) * math.sqrt(self.batch_size / 4)     # DIS needs high lr to converge faster. Adapt the lr linearly
        self.num_workers = max(4, self.batch_size)          # will be decreased to min(it, batch_size) at the initialization of the data_loader

        # Backbone settings
        _backbones = [
            'vgg16', 'vgg16bn', 'resnet50',

            'swin_v1_l', 'swin_v1_b',
            'swin_v1_s', 'swin_v1_t',

            'pvt_v2_b5', 'pvt_v2_b2',
            'pvt_v2_b1', 'pvt_v2_b0',

            'dino_v3_7b', 'dino_v3_h_plus', 'dino_v3_l',
            'dino_v3_b', 'dino_v3_s_plus', 'dino_v3_s',
        ]
        # Default swin_v1_b — matches weights/BiRefNet-DIS-bb_swin_v1_base-epoch_595.pth.
        # Overridable via env so a single run can switch backbone (e.g. swin_v1_l for the
        # general-resolution checkpoint) without editing this file; train.py sets it from
        # the YAML/--bb BEFORE any Config() is built, so all derivations below stay consistent.
        self.bb = os.environ.get('BIREFNET_BB') or _backbones[4]
        if self.bb not in _backbones:
            raise ValueError('BIREFNET_BB={!r} is not a known backbone. Choose from: {}'.format(self.bb, _backbones))
        self.freeze_bb = 'dino_v3' in self.bb
        self.lateral_channels_in_collection = {
            'vgg16': [512, 512, 256, 128], 'vgg16bn': [512, 512, 256, 128], 'resnet50': [2048, 1024, 512, 256],

            'dino_v3_7b': [4096] * 4, 'dino_v3_h_plus': [1280] * 4, 'dino_v3_l': [1024] * 4,
            'dino_v3_b': [768] * 4, 'dino_v3_s_plus': [384] * 4, 'dino_v3_s': [384] * 4,

            'swin_v1_l': [1536, 768, 384, 192], 'swin_v1_b': [1024, 512, 256, 128],
            'swin_v1_s': [768, 384, 192, 96], 'swin_v1_t': [768, 384, 192, 96],

            'pvt_v2_b5': [512, 320, 128, 64], 'pvt_v2_b2': [512, 320, 128, 64],
            'pvt_v2_b1': [512, 320, 128, 64], 'pvt_v2_b0': [256, 160, 64, 32],
        }[self.bb]
        if self.mul_scl_ipt == 'cat':
            self.lateral_channels_in_collection = [channel * 2 for channel in self.lateral_channels_in_collection]
        self.cxt = self.lateral_channels_in_collection[1:][::-1][-self.cxt_num:] if self.cxt_num else []

        # MODEL settings - inactive
        self.lat_blk = ['BasicLatBlk'][0]
        self.dec_channels_inter = ['fixed', 'adap'][0]
        self.auxiliary_classification = False       # Only for DIS5K, where class labels are saved in `dataset.py`.
        self.model = [
            'BiRefNet',
        ][0]

        # TRAINING settings - inactive
        self.preproc_methods = ['flip', 'enhance', 'rotate', 'blur', 'crop', 'letterbox'][:6 if not self.background_color_synthesis else 1]
        # Augmentation knobs (overridable per-run from train.py CLI/YAML):
        self.letterbox_fg = False        # True => letterbox bars are FOREGROUND (random tb/lr, black/white)
        self.letterbox_prob = 0.3        # probability the letterbox aug fires (when 'letterbox' in methods)
        self.crop_frac_area = False      # runtime wheel/random crop: interpret crop frac as AREA (else per-side)
        # Opt-in via 'aspect' / 'jpeg' in preproc_methods (see image_proc.random_aspect / random_jpeg):
        self.aspect_prob = 0.3           # P(aspect-ratio crop+stretch); simulates other source aspect ratios
        self.aspect_range = (0.5, 2.0)   # crop width/height ratio range (log-uniform), in model-input pixels
        self.aspect_min_area = 0.5       # min fraction of the frame the aspect crop keeps
        self.jpeg_prob = 0.5             # P(JPEG re-encode); deployment inputs are JPEG q90
        self.jpeg_quality = (70, 95)     # JPEG quality range (inclusive), drawn uniformly

        # --- Multi-domain (multi-view) training ---------------------------------------------
        # Generalize the finetune from interior-only to any car image (interior / exterior /
        # details / 360). All OFF by default => single-domain behaviour is byte-for-byte unchanged.
        # A row's view comes from an explicit `view` CSV column, else is derived from the legacy
        # `dataset` column (see view_mapping.py). Only these knobs change training behaviour:
        self.view_column = 'view'        # CSV column holding the canonical view/domain label
        self.view_from_dataset = True    # when `view` column absent, derive view from `dataset` col
        self.balance_views = False       # WeightedRandomSampler so each view is drawn equally often
        self.stratify_split = False      # hold out val_split PER view (else one global rng split)
        self.val_select_metric = 'micro' # best.pth selection: 'micro' (pooled) or 'macro' (mean over views)
        self.view_homogeneous_batches = False  # every train batch is one view (multi-decoder: 1 decoder/step)

        # --- Multi-decoder / multi-head architectures (pretraining-method experiments) ----------
        # Full encoder-decoder finetune with a per-view output stage. OFF by default ('single').
        #   'single'  : one shared decoder + one output head (baseline BiRefNet).
        #   'heads'   : one shared decoder trunk, N parallel 1x1 output convs (one per view).
        #   'decoders': N full decoders (one per view), shared encoder.
        # multidecoder_views is the ordered view list; a sample's view name -> its index selects the
        # head/decoder. The heads/decoders are initialized by cloning the pretrained single decoder.
        # Read from env so the model's own Config() (built inside BiRefNet.__init__) matches the
        # training run's choice — same mechanism as BIREFNET_BB (train.py exports these pre-import).
        self.multidecoder_mode = os.environ.get('BIREFNET_MD_MODE', 'single')
        self.multidecoder_views = [v for v in os.environ.get('BIREFNET_MD_VIEWS', '').split(',') if v]

        self.optimizer = ['Adam', 'AdamW'][1]
        self.lr_decay_epochs = [1e5]    # Set to negative N to decay the lr in the last N-th epoch.
        self.lr_decay_rate = 0.5
        # Loss
        if self.task in ['Matting']:
            self.lambdas_pix_last = {
                'bce': 30 * 1,
                'iou': 0.5 * 0,
                'iou_patch': 0.5 * 0,
                'mae': 100 * 1,
                'mse': 30 * 0,
                'triplet': 3 * 0,
                'reg': 100 * 0,
                'ssim': 10 * 1,
                'cnt': 5 * 0,
                'structure': 5 * 0,
            }
        elif self.task in ['General', 'General-2K']:
            self.lambdas_pix_last = {
                'bce': 30 * 1,
                'iou': 0.5 * 1,
                'iou_patch': 0.5 * 0,
                'mae': 100 * 1,
                'mse': 30 * 0,
                'triplet': 3 * 0,
                'reg': 100 * 0,
                'ssim': 10 * 1,
                'cnt': 5 * 0,
                'structure': 5 * 0,
            }
        else:
            self.lambdas_pix_last = {
                # not 0 means opening this loss
                # original rate -- 1 : 30 : 1.5 : 0.2, bce x 30
                'bce': 30 * 1,          # high performance
                'iou': 0.5 * 1,         # 0 / 255
                'iou_patch': 0.5 * 0,   # 0 / 255, win_size = (64, 64)
                'mae': 30 * 0,
                'mse': 30 * 0,         # can smooth the saliency map
                'triplet': 3 * 0,
                'reg': 100 * 0,
                'ssim': 10 * 1,          # help contours,
                'cnt': 5 * 0,          # help contours
                'structure': 5 * 0,    # structure loss from codes of MVANet. A little improvement on DIS-TE[1,2,3], a bit more decrease on DIS-TE4.
            }
        self.lambdas_cls = {
            'ce': 5.0
        }

        # PATH settings - inactive
        self.weights_root_dir = os.path.join(self.sys_home_dir, 'weights/cv')
        model_name_to_weights_file = {
            'dino_v3_7b': 'vit_7b_patch16_dinov3.lvd1689m.pth', 'dino_v3_h_plus': 'vit_huge_plus_patch16_dinov3.lvd1689m.pth',
            'dino_v3_l': 'vit_large_patch16_dinov3.lvd1689m.pth', 'dino_v3_b': 'vit_base_patch16_dinov3.lvd1689m.pth',
            'dino_v3_s_plus': 'vit_small_plus_patch16_dinov3.lvd1689m.pth', 'dino_v3_s': 'vit_small_patch16_dinov3.lvd1689m.pth',
            'swin_v1_l': 'swin_large_patch4_window12_384_22kto1k.pth', 'swin_v1_b': 'swin_base_patch4_window12_384_22kto1k.pth',
            'swin_v1_t': 'swin_tiny_patch4_window7_224_22kto1k_finetune.pth', 'swin_v1_s': 'swin_small_patch4_window7_224_22kto1k_finetune.pth',
            'pvt_v2_b5': 'pvt_v2_b5.pth', 'pvt_v2_b2': 'pvt_v2_b2.pth', 'pvt_v2_b1': 'pvt_v2_b1.pth', 'pvt_v2_b0': 'pvt_v2_b0.pth',
        }
        self.weights = {}
        for model_name, weights_file in model_name_to_weights_file.items():
            if 'dino_v3' in model_name:
                model_name_dir = 'DINOv3-timm'
            elif 'swin_v1' in model_name:
                model_name_dir = ''
            elif 'pvt_v2' in model_name:
                model_name_dir = ''
            else:
                model_name_dir = ''
            self.weights[model_name] = os.path.join(self.weights_root_dir, model_name_dir, weights_file)


        # Callbacks - inactive
        self.verbose_eval = True
        self.only_S_MAE = False

        # others
        self.device = [0, 'cpu'][0]     # .to(0) == .to('cuda:0')

        self.batch_size_valid = 1
        self.rand_seed = 7
        run_sh_file = [f for f in os.listdir('.') if 'train.sh' == f] + [os.path.join('..', f) for f in os.listdir('..') if 'train.sh' == f]
        if run_sh_file:
            with open(run_sh_file[0], 'r') as f:
                lines = f.readlines()
                self.save_last = int([l.strip() for l in lines if "'{}')".format(self.task) in l and 'val_last=' in l][0].split('val_last=')[-1].split()[0])
                self.save_step = int([l.strip() for l in lines if "'{}')".format(self.task) in l and 'step=' in l][0].split('step=')[-1].split()[0])


# Return task for choosing settings in shell scripts.
if __name__ == '__main__':
    import argparse


    parser = argparse.ArgumentParser(description='Only choose one argument to activate.')
    parser.add_argument('--print_task', action='store_true', help='print task name')
    parser.add_argument('--print_testsets', action='store_true', help='print validation set')
    args = parser.parse_args()

    config = Config()
    for arg_name, arg_value in args._get_kwargs():
        if arg_value:
            print(config.__getattribute__(arg_name[len('print_'):]))

