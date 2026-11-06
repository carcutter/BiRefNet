#!/usr/bin/env python3
"""Build a single-decoder checkpoint whose BACKBONE (bb.*) comes from one checkpoint and whose
everything-else (squeeze block, decoder, heads) comes from another.

Used by the frozen-encoder comparison (experiments/frozen-encoder-three-decoders): every arm gets
the same non-encoder init (the stock general decoder) and differs only in the frozen backbone, so
the comparison measures encoder quality, not decoder head start.

The --rest checkpoint must be in single-decoder format (keys `decoder.*`); the multidecoder
loader (BiRefNet.load_single_decoder_pretrained) then broadcasts that decoder into N per-view
decoders at train time.

    uv run python tools/merge_encoder_ckpt.py \
        --encoder runs/pretrain-method-heads/best.pth \
        --rest weights/BiRefNet-general-resolution_512x512-fp16-epoch_216.pth \
        --out runs/frozen-enc/enc-heads.pth
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import check_state_dict  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--encoder', required=True, help='checkpoint providing bb.* (backbone)')
    ap.add_argument('--rest', required=True, help='single-decoder checkpoint providing all non-bb.* keys')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    enc = check_state_dict(torch.load(args.encoder, map_location='cpu', weights_only=True))
    rest = check_state_dict(torch.load(args.rest, map_location='cpu', weights_only=True))
    if not any(k.startswith('decoder.') for k in rest):
        raise SystemExit('--rest must be a single-decoder checkpoint (no decoder.* keys found)')

    bb = {k: v for k, v in enc.items() if k.startswith('bb.')}
    rest_bb = {k for k in rest if k.startswith('bb.')}
    if set(bb) != rest_bb:
        raise SystemExit('backbone key mismatch: {} only in encoder, {} only in rest'.format(
            len(set(bb) - rest_bb), len(rest_bb - set(bb))))
    # Save everything in fp32: the trained encoders are fp32, and down-casting them to the
    # general checkpoint's fp16 would lose precision. (fp16 rest weights upcast losslessly.)
    f32 = lambda v: v.float() if v.is_floating_point() else v
    out = {k: f32(v) for k, v in rest.items() if not k.startswith('bb.')}
    out.update({k: f32(v) for k, v in bb.items()})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    torch.save(out, args.out)
    print('wrote {}: {} bb tensors from {}, {} other tensors from {}'.format(
        args.out, len(bb), args.encoder, len(out) - len(bb), args.rest))


if __name__ == '__main__':
    main()
