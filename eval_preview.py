"""Evaluate local/HF checkpoints on the fixed IAM split and save paired previews."""
import argparse
import os
from pathlib import Path

import torch

from evaluation import evaluate
from lib.utils import yaml2config
from networks import get_model
from networks.local_style import configure_basis_checkpoint


def load_model(config, checkpoint, device=None):
    cfg = yaml2config(config)
    if device:
        cfg.device = device
    configure_basis_checkpoint(cfg, checkpoint)
    if cfg.GenModel.get('local_style', False):
        # Older direct checkpoints used spatial routing after the second CBN.
        state = torch.load(checkpoint, map_location='meta', weights_only=True)
        keys = state['Generator']
        cfg.EncModel.split_local = any(k.startswith('local_backbone.') for k in state['StyleEncoder'])
        if 'blocks.0.0.local.query.weight' in keys:
            cfg.GenModel.local_routing = 'spatial'
        elif 'blocks.0.0.local.token_scores.weight' in keys:
            cfg.GenModel.local_routing = 'channel'
    model = get_model(cfg.model)(cfg)
    model.load(checkpoint)
    model.set_mode('eval')
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/configs.yml')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--ckpt', type=Path)
    group.add_argument('--hf-repo')
    p.add_argument('--hf-type', choices=('dataset', 'model'), default='dataset')
    p.add_argument('--hf-filename', default='last.pth')
    p.add_argument('--hf-revision')
    p.add_argument('--baseline-ckpt', type=Path, help='Optional independent HiGAN for the preview')
    p.add_argument('--data-root')
    p.add_argument('--device')
    p.add_argument('--output', type=Path, default=Path('runs/eval'))
    p.add_argument('--seed', type=int)
    p.add_argument('--num-previews', type=int, default=8)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--limit', type=int, help='Subset for pipeline tests only')
    p.add_argument('--mode', choices=['both','replication','cross'], default='both')
    p.add_argument('--local-off', action='store_true', help='Measure this checkpoint without local modulation')
    p.add_argument('--preview-only', action='store_true')
    args = p.parse_args()
    if args.data_root:
        os.environ['SPISGAN_ROOT'] = str(Path(args.data_root).resolve())
    if args.hf_repo:
        from huggingface_hub import hf_hub_download
        args.ckpt = hf_hub_download(args.hf_repo, args.hf_filename,
                                    repo_type=args.hf_type, revision=args.hf_revision)
    model = load_model(args.config, args.ckpt, args.device)
    if args.num_previews < 0 or (args.batch_size is not None and args.batch_size < 1):
        p.error('Require num-previews >= 0 and batch-size >= 1')
    if args.batch_size:
        model.opt.valid.batch_size = args.batch_size
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be positive')
    if args.preview_only and args.num_previews < 1:
        p.error('--preview-only requires at least one preview')
    baseline = None
    if args.baseline_ckpt:
        baseline = load_model('configs/higan_spisgan.yml', args.baseline_ckpt, args.device)
    modes = ('replication', 'cross') if args.mode == 'both' else (args.mode,)
    evaluate(model, args.output, modes=modes, seed=model.opt.seed if args.seed is None else args.seed,
             limit=args.limit, num_previews=args.num_previews, local=not args.local_off,
             metrics=not args.preview_only, baseline=baseline)


if __name__ == '__main__':
    main()
