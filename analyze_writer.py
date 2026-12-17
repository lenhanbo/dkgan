"""Compare generated and real target words using the checkpoint's writer head."""
from analyze_local import cases
import argparse
import csv
import json
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from evaluation import transcript, noise_for, save_preview
from eval_preview import load_model
from lib.spisgan import SpiSGANHDF5Dataset
from lib.datasets import Hdf5Dataset


@torch.inference_mode()
def main(a):
    torch.set_num_threads(4)
    out = a.output
    model = load_model(out/'inference.yml', a.ckpt, a.device)
    dev = model.device
    data = SpiSGANHDF5Dataset(a.data_root, 'test')
    pairs = cases(data, a.seed, a.per_writer)
    w = model.models.W

    def embedding(x):
        # Pre-classifier activations. Crop to valid widths before the backbone.
        feat = w.cnn_wid(w.cnn_backbone(x)).squeeze(2)
        pooled = feat[:, :, :x.size(-1)//16].mean(2)
        return normalize(w.linear_wid[:2](pooled), dim=1)

    def collate(indices):
        x,widths,*_ = Hdf5Dataset.collect_fn([data[i] for i in indices])
        return x.to(dev),widths.to(dev)

    real = {}
    targets = sorted((p[1] for p in pairs),key=lambda i:(int(data.img_lens[i])+15)//16)
    for _,g in groupby(targets, key=lambda i:(int(data.img_lens[i])+15)//16):
        ids = list(g)
        for j in range(0,len(ids),16):
            chunk = ids[j:j+16]
            x,_ = collate(chunk)
            real.update(zip(chunk,embedding(x)))
    rows=[]
    for _,g in groupby(pairs,key=lambda p:len(transcript(data,p[1]))):
        group = list(g)
        for j in range(0,len(group),16):
            refs,ids,_,_ = zip(*group[j:j+16])
            style,tokens = model.encode_reference(*collate(refs))
            y,n = model.label_converter.encode_batch([transcript(data,i) for i in ids])
            z = torch.cat((noise_for(model,ids,a.seed),style),dim=1)
            gt = torch.stack([real[i] for i in ids])
            scores = {}
            for key,t in [('on',tokens),('off',None),('mean',tokens.mean(1,keepdim=True)),
                          ('uniform',tokens)]:
                handles = []
                if key == 'uniform':
                    handles = [b[0].local.key.register_forward_hook(lambda m,x,y: torch.zeros_like(y))
                               for b in model.models.G.blocks]
                try:
                    im = model.models.G(z,y.to(dev),n.to(dev),t)
                    scores[key] = (gt*embedding(im)).sum(1).tolist()
                finally:
                    for handle in handles:
                        handle.remove()
            for j2,(i,ref,on,off) in enumerate(zip(ids,refs,scores['on'],scores['off'])):
                rows.append(dict(writer=int(data.wids[i]),target=i,ref=ref,on=on,off=off,delta=on-off,
                                 mean=scores['mean'][j2],uniform=scores['uniform'][j2]))
    with (out/'style.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    rng=np.random.default_rng(a.seed)
    writer_means=np.array([np.mean([r['delta'] for r in rows if r['writer']==w]) for w in sorted(set(r['writer'] for r in rows))])
    ci=np.quantile(rng.choice(writer_means,(5000,len(writer_means))).mean(1),[.025,.975])
    result={'samples':len(rows),'writers':len(writer_means),'writer_bootstrap_95':ci.tolist(),
            'writer_wins':int((writer_means>0).sum()),'sample_wins':sum(r['delta']>0 for r in rows),
            **{k:np.mean([r[k] for r in rows]).item() for k in ('on','off','delta')}}
    for key in ('uniform','mean'):
        diff = np.array([np.mean([r['on']-r[key] for r in rows if r['writer']==w])
                         for w in sorted(set(r['writer'] for r in rows))])
        result[key] = float(np.mean([r[key] for r in rows]))
        result['on_minus_'+key+'_95'] = np.quantile(
            rng.choice(diff,(5000,len(diff))).mean(1), [.025,.975]).tolist()
    print(result,flush=True)
    (out/'style.json').write_text(json.dumps(result,indent=2))
    examples=[]
    for i in np.random.default_rng(a.seed).permutation(len(rows)):
        r=rows[i]
        if len(transcript(data,r['target']))>=5 and len(transcript(data,r['ref']))>=4:
            examples.append((r['ref'],r['target']))
        if len(examples)>=10:
            break
    save_preview(model,data,out/'words.png',count=10,seed=a.seed,pairs=examples)
    data.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt',type=Path,default=Path('checkpoints/best.pt'))
    p.add_argument('--output',type=Path,default=Path('runs/best14'))
    p.add_argument('--data-root',type=Path,default=Path('../HiGAN-Contrastive/data/spisgan_hdf5'))
    p.add_argument('--seed',type=int,default=123456)
    p.add_argument('--per-writer',type=int,default=4)
    p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    main(p.parse_args())
