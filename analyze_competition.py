"""Paired inference probes for DKGAN spatial attention and competitive pooling."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from analyze_attention import cosine, off_diagonal
from lib.datasets import Hdf5Dataset
from lib.spisgan import SpiSGANHDF5Dataset
from lib.utils import yaml2config
from networks.module import StyleEncoder, WriterIdentifier


def probe(local, x, z, valid, trace, rng):
    def weights(t, temperature=1.):
        scores = t @ local.queries.T / (t.size(-1)**.5 * temperature)
        probs = scores.softmax(-1).masked_fill(~valid[..., None], 0)
        return F.normalize(probs.transpose(1, 2), p=1, dim=2, eps=1e-8)

    def sim(t):
        return off_diagonal(cosine(t))

    a = trace['assignment'].flatten(2)
    w = F.normalize(a, p=1, dim=2, eps=1e-8)
    s = w @ z
    torch.testing.assert_close(w, weights(z), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(s, trace['tokens_before'], rtol=1e-4, atol=1e-5)
    n = valid.sum(1)
    mass = a.sum(2) / n[:, None]
    # Intersection of normalized spatial distributions, 0 disjoint, 1 identical.
    overlap = 1 - torch.cdist(w,w,p=1)/2
    mean = (z * valid[...,None]).sum(1,keepdim=True) / n[:,None,None]
    norms = (s - mean).norm(dim=2) / s.norm(dim=2).clamp_min(1e-8)
    data = {
        'positions': n, 'assignment_overlap': off_diagonal(overlap),
        'assignment_cos':sim(w), 'effective_slots':mass.square().sum(1).reciprocal(),
        'active_top1':(F.one_hot(a.argmax(1), a.size(1)).bool() & valid[...,None]).any(1).sum(1),
        'mass_below_1pct':(mass<0.01).sum(1),
        'tokens':sim(s), 'no_spatial':sim(weights(x) @ x),
        'raw_values_fixed_weights':sim(w @ x),
        'raw_scores_fixed_values':sim(weights(x) @ z),
        'alignment_to_spatial_mean':F.cosine_similarity(s,mean,dim=2).mean(1),
        'relative_change_when_centered':norms.mean(1),
        'centered_values':sim(w @ (z-mean)),
        'token_3_vs_rest':(cosine(s)[:,2,:].sum(1)-1)/(s.size(1)-1),
    }
    for temp in (.5, 2.):
        wt = weights(z, temp)
        data[f'sim_T{temp}'] = sim(wt @ z)
        data[f'overlap_T{temp}'] = off_diagonal(1-torch.cdist(wt,wt,p=1)/2)
        data[f'empty_T{temp}'] = (wt.sum(-1)<.999).sum(1)
    # The same permutation for all slots keeps overlap and mass identical.
    # Invalid locations must remain invalid even for unequal reference widths.
    shuffled = []
    for _ in range(8):
        order = torch.rand(valid.shape,device=x.device,generator=rng).masked_fill(~valid,2).argsort(1)
        src = order.gather(1, (valid.long().cumsum(1)-1).clamp_min(0))
        shuffled.append(sim(w @ z.gather(1, src[...,None].expand_as(z))))
    data['shuffled_values'] = np.mean(shuffled,axis=0)
    # Permute the valid CNN sites before the actual attention and pooling.
    xp = torch.where(valid[...,None], x.gather(1,src[...,None].expand_as(x)),x)
    q = local.norm1(xp)
    zp = xp + local.spatial(q,q,q,key_padding_mask=~valid,need_weights=False)[0]
    sp = weights(zp) @ zp
    data['permutation_relative_error'] = (sp-s).flatten(1).norm(dim=1)/s.flatten(1).norm(dim=1)
    return {k:(v.cpu().numpy() if torch.is_tensor(v) else v) for k,v in data.items()}


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    dev, root = args.device, args.run
    cfg = yaml2config(root/'inference.yml')
    state = torch.load(args.ckpt, map_location='cpu', weights_only=True)
    e, writer = StyleEncoder(**cfg.EncModel), WriterIdentifier(**cfg.WidModel)
    e.load_state_dict(state['StyleEncoder'])
    writer.load_state_dict(state['WriterIdentifier'])
    e.to(dev).eval()
    writer.to(dev).eval()
    with (root/'pairs.csv').open(encoding='utf8') as f:
        cases = {int(r['ref']):r for r in csv.DictReader(f)}
    ds = SpiSGANHDF5Dataset(args.data_root,'test')
    refs = sorted(set(cases),key=lambda i:int(ds.img_lens[i]))
    rng = torch.Generator(device=dev).manual_seed(123456)
    rows = []
    for start in range(0,len(refs),12):
        ids = refs[start:start+12]
        images,widths,*_ = Hdf5Dataset.collect_fn([ds[i] for i in ids])
        cap, trace = {}, {}
        def capture(module, inputs, kwargs, out):
            cap['valid'] = ~kwargs['key_padding_mask']
            cap['z'] = cap['x'] + out[0]
        h1 = e.local.norm1.register_forward_pre_hook(lambda m,t: cap.update(x=t[0]))
        h2 = e.local.spatial.register_forward_hook(capture,with_kwargs=True)
        try:
            e(images.to(dev),widths.to(dev),writer.cnn_backbone,return_local=True,trace=trace)
        finally:
            h1.remove()
            h2.remove()
        stats = probe(e.local,trace=trace,rng=rng,**cap)
        for j,i in enumerate(ids):
            assert abs(float(cases[i]['token_cos_before'])-stats['tokens'][j]) < 1e-5
            rows.append(dict(ref=i,writer=int(ds.wids[i]),**{k:float(v[j]) for k,v in stats.items()}))
    ds.close()
    dest = root/'attention'
    dest.mkdir(exist_ok=True)
    with (dest/'competition.csv').open('w',newline='',encoding='utf8') as f:
        wt = csv.DictWriter(f,fieldnames=list(rows[0]))
        wt.writeheader()
        wt.writerows(rows)
    summary = {k:float(np.mean([r[k] for r in rows])) for k in stats}
    summary.update(samples=len(rows),writers=len(set(r['writer'] for r in rows)),
                   epoch=int(state['Epoch']),max_permutation_error=max(r['permutation_relative_error'] for r in rows))
    print(summary,flush=True)
    (dest/'competition.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('runs/best14'))
    p.add_argument('--data-root',type=Path,default=Path('../HiGAN-Contrastive/data/spisgan_hdf5'))
    p.add_argument('--ckpt',type=Path,default=Path('checkpoints/best.pt'))
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    main(p.parse_args())
