"""Synthesize IAM-alphabet text from one dark-on-light handwriting crop."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from eval_preview import load_model
from evaluation import noise_for, panel, synthesize


def read_reference(path):
    with Image.open(path) as src:
        src = ImageOps.exif_transpose(src).convert('RGBA')
        white = Image.new('RGBA', src.size, 'white')
        white.alpha_composite(src)
        width = max(1, round(32 * src.width / src.height))
        crop = white.convert('L').resize((width, 32), Image.Resampling.LANCZOS)
    canvas = Image.new('L', (max(16, width), 32), 'white')
    canvas.paste(crop)
    pixels = torch.from_numpy(np.array(canvas, dtype=np.float32)) / 127.5 - 1
    return pixels[None, None], torch.tensor([canvas.width])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/configs.yml')
    p.add_argument('--ckpt', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--text', required=True)
    p.add_argument('--output', type=Path, default=Path('runs/one_shot.png'))
    p.add_argument('--local-off', action='store_true')
    p.add_argument('--seed', type=int, default=123456)
    p.add_argument('--device')
    args = p.parse_args()
    if args.output.resolve() in (args.reference.resolve(), args.ckpt.resolve()):
        p.error('Choose a separate output file')
    model = load_model(args.config, args.ckpt, args.device)
    unknown = set(args.text) - set(model.alphabet[1:])
    if not args.text.strip() or unknown:
        p.error(f'Enter text from the IAM alphabet. Unsupported characters: {sorted(unknown)}')
    batch = read_reference(args.reference)
    labels, lengths = model.label_converter.encode_batch([args.text])
    noise = noise_for(model, [0], args.seed)
    image = synthesize(model, batch, labels, lengths, noise, local=not args.local_off)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    panel(image[0]).convert('L').save(args.output)
    print(args.output)


if __name__ == '__main__':
    main()
