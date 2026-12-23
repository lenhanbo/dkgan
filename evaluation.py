"""Reproducible paired one-shot evaluation for IAM, with uncropped previews."""
import csv
import io
import json
import zipfile
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Subset

from fid_kid import calculate_kid_fid
from lib.datasets import Hdf5Dataset, get_dataset


def transcript(dataset, index):
    start, length = int(dataset.lb_seek_idxs[index]), int(dataset.lb_lens[index])
    return ''.join(map(chr, dataset.lbs[start:start + length]))


def pairs_for(dataset, mode, seed, limit=None):
    """One target per record, independent of model weights and loader batch size."""
    if mode not in ('replication', 'cross'):
        raise ValueError(mode)
    writers = defaultdict(list)
    for i, writer in enumerate(dataset.wids):
        writers[int(writer)].append(i)
    rng = np.random.default_rng(seed)
    refs = {}
    if mode == 'cross':
        # Two distinct transcripts suffice to provide one valid alternative
        # for every target, even when a writer repeats a word many times.
        for group in writers.values():
            shuffled = rng.permutation(group).tolist()
            a = shuffled[0]
            text = transcript(dataset, a)
            b = next((i for i in shuffled if transcript(dataset, i) != text), None)
            if b is not None:
                for i in group:
                    refs[i] = b if transcript(dataset, i) == text else a
    ids = list(range(len(dataset))) if mode == 'replication' else sorted(refs)
    if limit:
        ids = rng.permutation(ids)[:limit].tolist()
    return [(refs.get(i, i), i) for i in ids]


def noise_for(model, indices, seed):
    # Each target gets the same noise even when its reference or batch changes.
    return torch.stack([torch.randn(model.noise_dim,
                                    generator=torch.Generator().manual_seed(seed + int(i)))
                        for i in indices]).to(model.device)


@torch.no_grad()
def synthesize(model, batch, labels, lengths, noise, local=True, trace=None):
    images, widths = batch[:2]
    device = model.device
    if local:
        mean, tokens = model.encode_reference(images.to(device), widths.to(device), trace=trace)
    else:
        mean = model.models.E(images.to(device), widths.to(device), model.models.W.cnn_backbone)
        tokens = None
    latent = torch.cat((noise.to(device), mean), dim=1)
    return model.models.G(latent, labels.long().to(device), lengths.to(device), tokens, trace)


def generate_batches(model, dataset, pairs, size, seed, local):
    for start in range(0, len(pairs), size):
        refs, ids = zip(*pairs[start:start + size])
        batch = Hdf5Dataset.collect_fn([dataset[i] for i in refs])
        labels, lengths = model.label_converter.encode_batch([transcript(dataset, i) for i in ids])
        images = synthesize(model, batch, labels, lengths, noise_for(model, ids, seed), local)
        yield images, lengths * model.opt.char_width


def panel(image):
    pixels = ((image.detach().cpu().squeeze(0) + 1) * 127.5).round().clamp(0, 255).byte()
    return Image.fromarray(pixels.numpy()).convert('RGB')


def comparison_pairs(dataset, seed):
    """Prefer readable style references and show different writers on the first page."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    texts = [transcript(dataset, i) for i in range(len(dataset))]
    for i in rng.permutation(len(dataset)).tolist():
        groups[int(dataset.wids[i])].append(i)
    first, rest = [], []
    for ids in groups.values():
        ids.sort(key=lambda i: not (texts[i].isalpha() and 4 <= len(texts[i]) <= 9))
        alt = next((j for j in ids if texts[j] != texts[ids[0]]), None)
        if alt is None:
            continue
        for pos, target in enumerate(ids):
            ref = ids[0] if texts[target] != texts[ids[0]] else alt
            (first if pos == 0 else rest).append((ref, target))
    return first + rest


def comparison_grid(page, titles):
    font = ImageFont.truetype(str(Path(__file__).parent / 'font/arial.ttf'), 16)
    col = max(286, 24 + 2 * max(pic.width for _, pics in page for pic in pics))
    canvas = Image.new('RGB', (len(titles)*col, 40 + 100*len(page)), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, canvas.width, 39), fill='#19354b')
    for j, title in enumerate(titles):
        draw.text((j*col+12, 10), title, font=font, fill='white')
    for k, (caption, pics) in enumerate(page):
        top = 40 + k*100
        draw.rectangle((0, top, canvas.width, top+26), fill='#edf3f6')
        draw.text((12, top+3), caption, font=font, fill='#19354b')
        for j, pic in enumerate(pics):
            canvas.paste(pic.resize((2*pic.width, 2*pic.height), Image.Resampling.NEAREST),
                         (j*col+12, top+30))
    return canvas


def save_replication_preview(dataset, folder, epoch, pairs):
    """Use the exact exported replication PNGs for the cross-content page's targets."""
    page = []
    with zipfile.ZipFile(folder / 'best_test.zip') as archive:
        for _, i in pairs:
            with archive.open(f'generated/{i:06d}.png') as f, Image.open(f) as img:
                page.append((f'Writer {int(dataset.wids[i])}    {transcript(dataset, i)}    #{i}',
                             [panel(dataset[i][0]), img.convert('RGB')]))
    canvas = comparison_grid(page, ('Reference = Ground truth', f'Replication  |  Epoch {epoch}'))
    canvas.save(folder / 'replication.png')


@torch.no_grad()
def save_best_comparisons(model, dataset, folder, epoch, rows):
    """Generate from a different word by the same writer, independently of FID/KID."""
    seed = model.opt.seed
    pairs = comparison_pairs(dataset, seed)
    if not pairs:
        raise ValueError("No writer with two different test transcripts")
    full = model.opt.valid.get('full_comparisons', True)
    if not full:
        pairs = pairs[:rows]
    path = folder / 'best_comparisons.zip'
    tmp = path.with_suffix('.zip.tmp')
    manifest = io.StringIO(newline='')
    csvout = csv.writer(manifest)
    csvout.writerow(['page', 'row', 'epoch', 'writer', 'reference_index', 'target_index',
                     'reference', 'target', 'noise_seed'])
    page = []
    offset = 0
    try:
        with zipfile.ZipFile(tmp, 'w') as archive:
            for images, widths in generate_batches(model, dataset, pairs, model.opt.valid.batch_size,
                                                   seed, local=True):
                for image, width in zip(images.cpu(), widths.tolist()):
                    r, t = pairs[offset]
                    writer = int(dataset.wids[t])
                    src, dst = transcript(dataset, r), transcript(dataset, t)
                    name = f'page_{offset // rows + 1:04d}.png'
                    csvout.writerow([name, len(page)+1, epoch, writer, r, t, src, dst, seed+t])
                    page.append((f'Writer {writer}     {src}  →  {dst}',
                                 [panel(dataset[r][0]), panel(dataset[t][0]), panel(image[..., :width])]))
                    offset += 1
                    if len(page) < rows and offset < len(pairs):
                        continue
                    canvas = comparison_grid(page, ('Reference', 'Ground truth', f'Generated  |  Epoch {epoch}'))
                    buf = io.BytesIO()
                    canvas.save(buf, format='PNG', compress_level=2)
                    archive.writestr(name, buf.getvalue())
                    if offset == len(page):
                        (folder / 'final_generated.png').write_bytes(buf.getvalue())
                    page.clear()
            if offset != len(pairs):
                raise ValueError(f'Expected {len(pairs)} comparisons, got {offset}')
            archive.writestr('pairs.csv', manifest.getvalue())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def save_test_archive(model, source, batches, folder, best):
    """Stream valid-width grayscale PNGs, indexed by the original test record."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'best_test.zip'
    tmp = path.with_suffix('.zip.tmp')
    manifest = io.StringIO(newline='')
    writer = csv.writer(manifest)
    writer.writerow(['filename', 'test_index', 'writer_id', 'text', 'width'])
    count = 0
    try:
        with zipfile.ZipFile(tmp, 'w') as archive:
            for images, widths, labels, lengths, writers in batches:
                indices = list(range(count, count + len(images)))
                if model.opt.training.sort_input:
                    # Invert Hdf5Dataset.sort_collect_fn's within-batch permutation.
                    sizes = [source[i][0].size(-1) for i in indices]
                    indices = [indices[j] for j in np.argsort(sizes)[::-1]]
                for i, img, width, label, length, wid in zip(
                        indices, images.cpu(), widths.tolist(), labels.cpu(), lengths.tolist(), writers.tolist()):
                    img = img[..., :width]
                    filename = f'generated/{i:06d}.png'
                    with archive.open(filename, 'w') as stream:
                        panel(img).convert('L').save(stream, format='PNG')
                    text = model.label_converter.decode(label[:length], raw=True)
                    writer_id = int(source.wids[i]) if hasattr(source, 'wids') else wid
                    writer.writerow([filename, i, writer_id, text, width])
                    count += 1
            if count != len(source):
                raise ValueError(f'Expected {len(source)} test images, generated {count}')
            archive.writestr('manifest.csv', manifest.getvalue())
            archive.writestr('metrics.json', json.dumps(best, indent=2))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


@torch.no_grad()
def save_preview(model, dataset, path, count=8, seed=123456, baseline=None,
                 diagnostics=False, pairs=None):
    """Reference, GT, optional independent HiGAN, then OFF/ON with identical noise."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    model.set_mode('eval')
    if baseline is not None:
        baseline.set_mode('eval')
    if pairs is None:
        pairs = pairs_for(dataset, 'cross', seed, limit=count)
    if not pairs:
        raise ValueError('No eligible reference/target pairs for preview')
    has_local = model.models.G.local_style
    titles = ['Reference', 'Ground truth']
    if baseline is not None:
        titles.append('HiGAN')
    titles += ['Local OFF', 'Local ON'] if has_local else ['Generated']
    rows = []
    for row, (r, i) in enumerate(pairs[:count]):
        ref, target = dataset[r], dataset[i]
        batch = Hdf5Dataset.collect_fn([ref])
        labels, lengths = model.label_converter.encode_batch([transcript(dataset, i)])
        noise = noise_for(model, [i], seed)
        inputs = (batch, labels, lengths, noise)
        pictures = [ref[0], target[0]]
        if baseline is not None:
            pictures.append(synthesize(baseline, *inputs, local=False)[0])
        pictures.append(synthesize(model, *inputs, local=False)[0])
        if has_local:
            trace = {} if diagnostics and row == 0 else None
            pictures.append(synthesize(model, *inputs, trace=trace)[0])
            if trace is not None:
                save_diagnostics(trace, path.parent)
        caption = f"writer {int(dataset.wids[i])}    {transcript(dataset, r)}  ->  {transcript(dataset, i)}"
        rows.append((caption, [panel(x) for x in pictures]))
    col = max(186, 16 + 2 * max(pic.width for _, pics in rows for pic in pics))
    canvas = Image.new('RGB', (col * len(titles), 38 + len(rows) * 102), '#f2f5f9')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('font/arial.ttf', 15)
    draw.rectangle((0, 0, canvas.width, 35), fill='#19354b')
    for j, title in enumerate(titles):
        draw.text((j * col + 8, 9), title, fill='white', font=font)
    for row, (caption, pics) in enumerate(rows):
        top = 38 + row * 102
        draw.text((8, top + 2), caption, fill='#234e69', font=font)
        for j, pic in enumerate(pics):
            canvas.paste(pic.resize((2 * pic.width, 2 * pic.height), Image.Resampling.NEAREST),
                         (j * col + 8, top + 25))
    canvas.save(path)


def save_diagnostics(trace, output):
    def cosine(t):
        x = torch.nn.functional.normalize(t[0].flatten(1).float(), dim=1)
        return (x @ x.T).cpu().tolist()

    stats = {name: cosine(trace[name]) for name in ('tokens_before', 'tokens')}
    maps = {name: trace[name][0].cpu().numpy()
            for name in ('assignment', 'reference_valid') if name in trace}
    for stage in ('block1', 'block2', 'block3'):
        item = trace[stage]
        maps[stage] = item['routing'][0].cpu().numpy()
        if 'channel_gate' in item:
            for key in ('channel_gate', 'filters'):
                maps[stage + '_' + key] = item[key][0].cpu().numpy()
        stats[stage] = {'scale': float(item['scale']), 'ratio': float(item['ratio'][0]),
                        'kernel_cosine': cosine(item['kernels'])}
    np.savez_compressed(output / 'maps.npz', **maps)
    (output / 'diagnostics.json').write_text(json.dumps(stats, indent=2))


def evaluate(model, output, modes=('replication', 'cross'), seed=123456,
             limit=None, num_previews=8, local=True, metrics=True, baseline=None):
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    model.set_mode('eval')
    cfg = model.opt
    data = get_dataset(cfg.dataset, cfg.valid.dset_split)
    real = data if cfg.valid.dset_name == cfg.dataset else get_dataset(
        cfg.valid.dset_name, cfg.valid.dset_split)
    if len(real) != len(data):
        raise ValueError('Reference and real datasets must be index aligned')
    results = {}
    for mode in modes:
        pairs = pairs_for(data, mode, seed, limit)
        if not pairs:
            raise ValueError(f'No eligible pairs for {mode}')
        dest = output / mode
        dest.mkdir(exist_ok=True)
        with (dest / 'pairs.csv').open('w', encoding='utf8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['writer', 'reference_index', 'target_index', 'reference', 'target'])
            for r, i in pairs:
                writer.writerow([int(data.wids[i]), r, i, transcript(data, r), transcript(data, i)])
        if num_previews:
            order = np.random.default_rng(seed).permutation(len(pairs))[:num_previews]
            save_preview(model, data, dest / 'preview.png', num_previews, seed, baseline,
                         diagnostics=True, pairs=[pairs[i] for i in order])
        scores = {'samples': len(pairs), 'seed': seed, 'mode': mode, 'dims': cfg.valid.dims,
                  'local': bool(model.models.G.local_style and local), 'dataset': cfg.dataset,
                  'split': cfg.valid.dset_split, 'preprocess': 'spisgan_pad1_crop4h'}
        if metrics:
            if len(pairs) < 3:
                raise ValueError('FID/KID require at least 3 samples for this estimator')
            bs = cfg.valid.batch_size
            loader = DataLoader(Subset(real, [i for _, i in pairs]), batch_size=bs,
                                collate_fn=Hdf5Dataset.metric_collect_fn, shuffle=False)
            generated = generate_batches(model, data, pairs, bs, seed, local)
            state = np.random.get_state()
            try:
                np.random.seed(seed)
                with torch.no_grad():
                    scores.update(calculate_kid_fid(cfg.valid, loader, generated, None, model.device))
            finally:
                np.random.set_state(state)
            if not all(math.isfinite(scores[k]) for k in ('FID', 'KID', 'KID_raw')):
                raise FloatingPointError('Non-finite FID or KID')
        print(json.dumps(scores, indent=2))
        results[mode] = scores
        (dest / 'metrics.json').write_text(json.dumps(scores, indent=2))
        (output / 'metrics.json').write_text(json.dumps(results, indent=2))
    return results
