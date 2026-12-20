"""Train HiGAN or DKGAN with the same data and losses."""
import argparse
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from munch import unmunchify

from lib.utils import yaml2config
from networks import get_model
from networks.local_style import configure_basis_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/configs.yml')
    parser.add_argument('--data-root')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device')
    parser.add_argument('--epochs', type=int, help='Total epochs, including any resumed epochs')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--sample-every', type=int)
    parser.add_argument('--resume', type=Path, help='Path to resume.pth, including optimizer states')
    parser.add_argument('--max-steps', type=int, help='Short test only. Disables automatic evaluation.')
    parser.add_argument('--auto-eval', action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    cfg = yaml2config(args.config)
    if args.resume:
        configure_basis_checkpoint(cfg, args.resume)
    if args.data_root:
        os.environ['SPISGAN_ROOT'] = str(Path(args.data_root).resolve())
    if args.device:
        cfg.device = args.device
    for key, value in [('epochs', args.epochs), ('batch_size', args.batch_size),
                       ('workers', args.workers), ('sample_iter_val', args.sample_every),
                       ('auto_eval', args.auto_eval)]:
        if value is not None:
            cfg.training[key] = value
    if cfg.training.batch_size < 2 or cfg.training.epochs < 1:
        parser.error('Training requires batch-size >= 2 and epochs >= 1')
    if cfg.training.workers < 0 or cfg.training.sample_iter_val < 0:
        parser.error('workers and sample-every must be non-negative')
    if args.max_steps is not None:
        if args.max_steps < 1:
            parser.error('max-steps must be positive')
        cfg.training.auto_eval = cfg.training.validate_during_training = False
        cfg.training.print_iter_val = 1
    if cfg.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('Enable GPU or select --device cpu')
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    out = args.output or Path('runs') / (Path(args.config).stem + datetime.now().strftime('-%m%d-%H%M%S'))
    out.mkdir(parents=True, exist_ok=True)
    if (out / cfg.training.ckpt_dir / 'last.pth').exists() and not args.resume:
        parser.error('Run already exists. Specify --resume or choose another --output.')
    config_file = out / 'config.yml'
    config_file.write_text(yaml.safe_dump(unmunchify(cfg), sort_keys=False), encoding='utf8')
    model = get_model(cfg.model)(cfg, str(out))
    model.train(resume=args.resume, max_steps=args.max_steps)
    if cfg.training.get('auto_eval', False):
        from evaluation import evaluate
        evaluate(model, out / 'evaluation', seed=cfg.seed)


if __name__ == '__main__':
    main()
