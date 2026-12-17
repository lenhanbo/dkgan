"""Measure cosine at the two attention boundaries on the references in pairs.csv."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from lib.datasets import Hdf5Dataset
from lib.spisgan import SpiSGANHDF5Dataset
from lib.utils import yaml2config
from networks.module import StyleEncoder, WriterIdentifier


def cosine(x):
    x = normalize(x.float(), dim=-1)
    return x @ x.transpose(1, 2)


def off_diagonal(matrix, valid=None):
    b, n, _ = matrix.shape
    mask = (~torch.eye(n, dtype=torch.bool, device=matrix.device)).expand(b, -1, -1)
    if valid is not None:
        mask = mask & valid[:, :, None] & valid[:, None, :]
    return ((matrix * mask).sum((1, 2)) / mask.sum((1, 2))).cpu().numpy()


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    root, device = args.run, args.device
    cfg = yaml2config(root / 'inference.yml')
    state = torch.load(args.ckpt, map_location='cpu', weights_only=True)
    encoder = StyleEncoder(**cfg.EncModel)
    writer = WriterIdentifier(**cfg.WidModel)
    encoder.load_state_dict(state['StyleEncoder'])
    writer.load_state_dict(state['WriterIdentifier'])
    encoder.to(device).eval()
    writer.to(device).eval()
    local = encoder.local
    with (root / 'pairs.csv').open(encoding='utf8') as stream:
        cases = {int(r['ref']): r for r in csv.DictReader(stream)}
    ds = SpiSGANHDF5Dataset(args.data_root, 'test')
    refs = sorted(set(cases.keys()), key=lambda i: int(ds.img_lens[i]))
    captured = {}

    def spatial_hook(module, inputs, kwargs, output):
        captured['valid'] = ~kwargs['key_padding_mask']
        captured['spatial_after'] = captured['spatial_before'] + output[0]

    def norm_hook(key):
        def hook(module, inputs, output):
            captured[key + '_before'] = inputs[0]
            captured[key + '_norm'] = output
        return hook

    hooks = [local.norm1.register_forward_hook(norm_hook('spatial')),
             local.norm2.register_forward_hook(norm_hook('tokens')),
             local.spatial.register_forward_hook(spatial_hook, with_kwargs=True)]
    rows, matrices, errors = [], [], []
    for start in range(0, len(refs), 12):
        batch = refs[start:start + 12]
        images, widths, *_ = Hdf5Dataset.collect_fn([ds[i] for i in batch])
        captured.clear()
        trace = {}
        _, out = encoder(images.to(device), widths.to(device), writer.cnn_backbone,
                         return_local=True, trace=trace)
        assert torch.equal(captured['tokens_before'], trace['tokens_before'])
        valid = captured['valid']
        assert torch.equal(valid, trace['assignment'].flatten(2).sum(1)>0)
        stats = {key: off_diagonal(cosine(captured[key]), valid)
                 for key in ('spatial_before', 'spatial_norm', 'spatial_after')}
        mats = [cosine(x) for x in (captured['tokens_before'], captured['tokens_norm'], out)]
        matrices.append(torch.stack(mats, 1).cpu().numpy())
        for key, mat in zip(('tokens_before', 'tokens_norm', 'tokens_after'), mats):
            stats[key] = off_diagonal(mat)
        for j, idx in enumerate(batch):
            row = dict(ref=idx, writer=int(ds.wids[idx]), positions=int(valid[j].sum()),
                       **{k:float(v[j]) for k,v in stats.items()})
            assert row['writer'] == int(cases[idx]['writer'])
            for key, prev in [('tokens_before','token_cos_before'),('tokens_after','token_cos')]:
                errors.append(abs(row[key]-float(cases[idx][prev])))
            rows.append(row)
    for hook in hooks:
        hook.remove()
    ds.close()
    dest = root/'attention'
    dest.mkdir(exist_ok=True)
    with (dest/'attention.csv').open('w',newline='',encoding='utf8') as f:
        table = csv.DictWriter(f,fieldnames=rows[0])
        table.writeheader()
        table.writerows(rows)
    avg = np.concatenate(matrices).mean(axis=0, dtype=np.float64)
    old = np.load(root/'mean_maps.npz')
    print('Max per-image discrepancy:', max(errors), 'mean:',np.mean(errors))
    print('Max mean matrix discrepancy:',np.max(np.abs(avg[[0,2]]-np.stack([old['tokens_before'],old['tokens']]))))
    for name, mat in zip(('before','norm','after'),avg):
        np.savetxt(dest/(name+'.csv'),mat,delimiter=',',fmt='%.8f')
    summary = dict(epoch=int(state['Epoch']), samples=len(rows), writers=len(set(r['writer'] for r in rows)))
    for key in stats:
        values = np.array([r[key] for r in rows])
        summary[key] = dict(mean=float(values.mean()),median=float(np.median(values)))
    for prefix in ['spatial','tokens']:
        delta = np.array([r[prefix+'_after']-r[prefix+'_before'] for r in rows])
        summary[prefix+'_delta'] = dict(mean=float(delta.mean()), positive=int((delta>0).sum()))
    i,j = np.triu_indices(len(avg[0]),1)
    for key, arg in [('min',np.argmin),('max',np.argmax)]:
        t=arg(avg[0,i,j])
        summary[key] = [int(i[t])+1,int(j[t])+1,float(avg[0,i[t],j[t]])]
    summary['pairs_increased']=int((avg[2,i,j]>avg[0,i,j]).sum())
    print(summary,flush=True)
    (dest/'attention.json').write_text(json.dumps(summary,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('runs/best14'))
    p.add_argument('--data-root',type=Path,default=Path('../HiGAN-Contrastive/data/spisgan_hdf5'))
    p.add_argument('--ckpt',type=Path,default=Path('checkpoints/best.pt'))
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    run(p.parse_args())
