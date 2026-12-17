"""Paired, one-reference DKGAN diagnostics. Run from the directory containing train.py."""
import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from evaluation import noise_for, transcript
from lib.datasets import Hdf5Dataset
from lib.spisgan import SpiSGANHDF5Dataset
from lib.utils import yaml2config
from networks import get_model


def edit(a, b):
    row = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        old, row = row, [i]
        for j, right in enumerate(b, 1):
            row.append(min(row[-1]+1, old[j]+1, old[j-1]+(left != right)))
    return row[-1]


def similarity(x):
    x = F.normalize(x.flatten(2), dim=-1)
    return (x @ x.transpose(1, 2)).cpu().numpy()


def entropy(x):
    return -(x * x.clamp_min(1e-30).log()).sum(1) / math.log(x.size(1))


def cases(ds, seed, per_writer):
    by_writer = defaultdict(dict)
    for i, w in enumerate(ds.wids):
        t = transcript(ds, i)
        if t.isascii() and t.isalpha() and 3 <= len(t) <= 9:
            by_writer[int(w)].setdefault(t, i)
    rng = np.random.default_rng(seed)
    # Distinct reference and target words per writer. The next writer supplies
    # the control tokens. Each inference uses exactly one reference.
    groups = []
    for w in sorted(by_writer):
        chosen = rng.permutation(list(by_writer[w].values())).tolist()
        if len(chosen) >= 2 * per_writer:
            groups.append(chosen[:2*per_writer])
    if len(groups) < 2:
        raise ValueError('Too few writers. Reduce --per-writer.')
    rng.shuffle(groups)
    pairs = []
    for k, group in enumerate(groups):
        other = groups[(k+1) % len(groups)]
        for j in range(0, len(group), 2):
            pairs.append((group[j], group[j+1], other[j], group[(j+2) % len(group)]))
    return sorted(pairs, key=lambda p: len(transcript(ds, p[1])))


@torch.inference_mode()
def run(a):
    torch.set_num_threads(4)
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    state = torch.load(a.ckpt, map_location='cpu', weights_only=True)
    k = state['StyleEncoder']['local.queries'].shape[0]
    cfg = yaml2config(a.config)
    cfg.EncModel.local_tokens = k
    cfg.device = a.device
    config = yaml.safe_load(a.config.read_text())
    config['EncModel']['local_tokens'] = k
    config['device'] = a.device
    (out / 'inference.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    model = get_model(cfg.model)(cfg)
    for module in model.models.values():
        module.load_state_dict(state[type(module).__name__], strict=True)
    model.set_mode('eval')
    info = {key: state.get(key) for key in ('Epoch', 'FID', 'KID', 'evaluation')}
    del state
    dev = model.device
    G, R = model.models.G, model.models.R
    ds = SpiSGANHDF5Dataset(a.data_root, 'test')
    pairs = cases(ds, a.seed, a.per_writer)
    refs = sorted(set(p[0] for p in pairs), key=lambda i: int(ds.img_lens[i]))
    blocks = [b[0].local for b in G.blocks]
    print('Loaded', info, 'K=', k, 'samples=', len(pairs), 'device=', dev, flush=True)
    rows, cache = [], {}
    maps = defaultdict(list)
    start = perf_counter()
    for pos in range(0, len(refs), a.batch):
        chunk = refs[pos:pos+a.batch]
        images, widths, *_ = Hdf5Dataset.collect_fn([ds[i] for i in chunk])
        trace = {}
        style, tokens = model.encode_reference(images.to(dev), widths.to(dev), trace=trace)
        before, after = (similarity(trace[name]) for name in ('tokens_before', 'tokens'))
        for j, idx in enumerate(chunk):
            assignment = trace['assignment'][j].flatten(1)
            assignment = assignment[:, assignment.sum(0)>0]
            data = dict(assignment_H=float(entropy(assignment.T).mean()),
                        token_cos_before=float(before[j][~np.eye(k,dtype=bool)].mean()),
                        token_cos=float(after[j][~np.eye(k,dtype=bool)].mean()))
            for name, mat in [('tokens', after[j]), ('tokens_before', before[j]),
                              ('assignment', assignment.mean(1).cpu().numpy())]:
                maps[name].append(mat)
            cache[idx] = (style[j], tokens[j], data)
    print('Encoded',len(cache),'references',flush=True)
    for length, group in groupby(pairs,key=lambda p: len(transcript(ds,p[1]))):
        subset = list(group)
        for pos in range(0, len(subset), a.batch):
            r, ids, donor, same = zip(*subset[pos:pos+a.batch])
            def get(indices, slot):
                return torch.stack([cache[i][slot] for i in indices])
            texts = [transcript(ds,i) for i in ids]
            labels,lens = model.label_converter.encode_batch(texts)
            labels,lens = labels.to(dev),lens.to(dev)
            noise = noise_for(model, ids, a.seed)
            style,tokens = get(r,0),get(r,1)
            latent = torch.cat([noise,style],1)
            trace = {}
            on = G(latent,labels,lens,tokens,trace)
            off = G(latent,labels,lens)
            stats = {}
            def compare(tag, other):
                stats[tag] = (other-on).abs().flatten(1).mean(1).cpu().numpy()/2
            compare('off',off)
            compare('local_other', G(latent,labels,lens,get(donor,1)))
            compare('local_same', G(latent,labels,lens,get(same,1)))
            compare('global_other', G(torch.cat([noise,get(donor,0)],1),labels,lens,tokens))
            compare('global_same', G(torch.cat([noise,get(same,0)],1),labels,lens,tokens))
            compare('noise', G(torch.cat([noise_for(model,ids,a.seed+100000),style],1),labels,lens,tokens))
            compare('mean_token', G(latent, labels, lens, tokens.mean(1,keepdim=True)))
            for b,block in enumerate(blocks,1):
                name = 'block'+str(b)
                tr = trace[name]
                route = tr['routing']
                maps[name+'_routing'].extend(route.mean((2,3)).cpu().numpy())
                cos = similarity(tr['kernels'])
                maps[name+'_kernels'].extend(cos)
                stats[name+'_kernel_cos'] = cos[:,~np.eye(k,dtype=bool)].mean(1)
                stats[name+'_H'] = entropy(route).mean((1,2)).cpu().numpy()
                stats[name+'_max'] = route.max(1).values.mean((1,2)).cpu().numpy()
                stats[name+'_ratio'] = tr['ratio'].cpu().numpy()
                scale = block.scale.clone()
                try:
                    block.scale.zero_()
                    compare(name+'_off', G(latent,labels,lens,tokens))
                finally:
                    block.scale.copy_(scale)
            # Zero routing keys to obtain equal mixture weights without
            # changing the token-specific kernels.
            handles = [m.key.register_forward_hook(lambda m,x,y: torch.zeros_like(y)) for m in blocks]
            try:
                compare('uniform',G(latent,labels,lens,tokens))
            finally:
                for h in handles:
                    h.remove()
            if not rows or (length==6 and pos==0):
                np.savez_compressed(out/'example.npz', reference=ds[r[0]][0].numpy()[0],
                                    on=on[0,0].cpu().numpy(), off=off[0,0].cpu().numpy(),
                                    **{'block'+str(b): trace['block'+str(b)]['routing'][0].cpu().numpy() for b in range(1,4)})
            predictions = {}
            for key,x in [('on',on),('off',off)]:
                pred=R(x).argmax(-1)[:,:length*2].tolist()
                predictions[key]=[''.join(model.alphabet[c] for c,_ in groupby(seq) if c) for seq in pred]
            for j,idx in enumerate(ids):
                row=dict(writer=int(ds.wids[idx]),ref=r[j],target=idx,donor=donor[j],same=same[j],
                         ref_text=transcript(ds,r[j]),text=texts[j],**cache[r[j]][2])
                row.update({key:float(v[j]) for key,v in stats.items()})
                for key,pred in predictions.items():
                    row[key+'_ctc']=pred[j]
                    row[key+'_edits']=edit(pred[j],texts[j])
                rows.append(row)
        print('length',length,'completed',len(rows),round(perf_counter()-start,2),'s',flush=True)
    ds.close()
    with (out/'pairs.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out/'mean_maps.npz',**{name:np.mean(v,0) for name,v in maps.items()})
    def summarize(key):
        values=np.array([r[key] for r in rows])
        return {'mean':float(values.mean()), 'median':float(np.median(values)),
                'p90':float(np.quantile(values,.9))}
    result=dict(checkpoint=info,seed=a.seed,tokens=k, device=str(dev), torch=str(torch.__version__),
                writers=len(set(r['writer'] for r in rows)),samples=len(rows),
                scales=[m.scale.item() for m in blocks],interaction_gate=model.models.E.local.gate.item(),
                peak_MiB=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=='cuda' else None,
                elapsed_seconds=perf_counter()-start,
                stats={key:summarize(key) for key,v in rows[0].items() if isinstance(v,float)})
    for name in ('on','off'):
        result[name+'_internal_CER']=sum(r[name+'_edits'] for r in rows)/sum(len(r['text']) for r in rows)
        result[name+'_internal_WER']=sum(r[name+'_edits']>0 for r in rows)/len(rows)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt',type=Path,default=Path('checkpoints/best.pt'))
    p.add_argument('--config',type=Path,default=Path('configs/configs.yml'))
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--data-root',type=Path,default=Path('../HiGAN-Contrastive/data/spisgan_hdf5'))
    p.add_argument('--output',type=Path,default=Path('runs/best14'))
    p.add_argument('--seed',type=int,default=123456)
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--per-writer',type=int,default=4)
    args=p.parse_args()
    if args.per_writer<2 or args.batch<1:
        p.error('--per-writer must be >=2 and --batch >=1')
    run(args)
