"""Paired historical sensitivity, separate from the R2-only analysis."""
import json
import tempfile
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from validate import HERE, ROOT, TEST, MODELS, CELLS, EXPECTED, validate, sha


def main(out):
    old, new = ROOT/'results', HERE/'raw'
    with tempfile.TemporaryDirectory() as tmp:
        for m in MODELS:
            for ident in (old/m).glob('20260806*/run_identity.json'):
                files = sorted(EXPECTED) + ['run_identity.json']
                if m != MODELS[0]:
                    files.append('failures.jsonl')
                for rel in files:
                    target = Path(tmp)/m/ident.parent.name/rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(ident.parent/rel,target)
        validate(Path(tmp), historical=True)
    validate(new)
    out.mkdir(exist_ok=False, parents=True)
    ref = pd.read_csv(TEST, keep_default_na=False)
    ids = {sha(x): i for i, x in enumerate(ref.shas)}
    bounds = pd.read_csv(HERE/'boundaries.csv')
    rng = np.random.default_rng(20261216)
    rows, detail, common = [], [], {}
    for model in MODELS:
        runs = [sorted(p.parent for p in (base/model).glob('*/run_identity.json')) for base in (old,new)]
        assert all(d.name.startswith('20260806') for d in runs[0])
        for msg,b in CELLS:
            flags = bounds[(bounds.with_message==msg)&(bounds.budget==b)].set_index('test_row').changed.sort_index()
            assert flags.index.equals(ref.index) and set(flags)<= {0,1}
            blocks = []
            for rep,(a,z) in enumerate(zip(*runs),1):
                pair = pd.DataFrame(index=ref.index)
                for name,d in [('aug',a),('r2',z)]:
                    f = pd.read_csv(d/f'msg{int(msg)}/{b}_zs.csv')
                    f.index = f.shas.map(lambda x:ids[sha(x)])
                    pair[name] = (7*f.hamming_loss).round()
                    pair[name+'_pred'] = f.predicted_types.map(lambda x:tuple(sorted(json.loads(x))))
                pair['switch'] = (pair.aug_pred!=pair.r2_pred).where(pair[['aug','r2']].notna().all(axis=1)).astype(float)
                blocks.append(pair[['aug','r2','switch']])
                for changed in (0,1):
                    sub=pair[flags==changed]
                    detail.append(dict(model=model,msg=int(msg),budget=b,repeat=rep,aug_run=a.name,r2_run=z.name,changed=changed,
                        total=len(sub),invalid_aug=sub.aug.isna().sum(),invalid_r2=sub.r2.isna().sum(),
                        paired=sub.switch.count(),prediction_switches=int(sub.switch.sum())))
            stack=pd.concat(blocks)
            avg=stack.groupby(level=0).mean()
            complete=stack.groupby(level=0).count().min(axis=1)==3
            common[model,msg,b]=avg[complete][['aug','r2']]/7
            for group in ['all','changed','unchanged']:
                mask=flags.notna() if group=='all' else flags.eq(int(group=='changed'))
                x=avg[complete & mask]; n=len(x)
                record=dict(model=model,msg=int(msg),budget=b,scope=group,eligible=mask.sum(),n=n)
                rows.append(record)
                if not n: continue
                diff=(x.r2-x.aug)/7
                counts=np.rint(diff*21).astype(int)
                by=diff.groupby(ref.repo.loc[x.index]).agg(['sum','size'])
                ix=rng.integers(len(by),size=(20000,len(by)))
                boot=by['sum'].to_numpy()[ix].sum(axis=1)/by['size'].to_numpy()[ix].sum(axis=1)
                lo,hi=np.quantile(boot,[.025,.975])
                record.update(repos=len(by),aug_hl=x.aug.mean()/7,r2_hl=x.r2.mean()/7,delta=diff.mean(),lo=lo,hi=hi,
                    improved=(counts<0).sum(),worsened=(counts>0).sum(),switches=int(round(x.switch.sum()*3)),
                    p=wilcoxon(counts,method='approx').pvalue if counts.any() else 1.)
    table=pd.DataFrame(rows)
    ordered=table.p.dropna().sort_values()
    table.loc[ordered.index,'holm']=(ordered*np.arange(len(ordered),0,-1)).cummax().clip(upper=1)
    table.to_csv(out/'paired.csv',index=False)
    pd.DataFrame(detail).to_csv(out/'repeats.csv',index=False)
    matched=[]
    for msg,b in CELLS:
        shared=sorted(set.intersection(*(set(common[m,msg,b].index) for m in MODELS)))
        for m in MODELS:
            x=common[m,msg,b].loc[shared]
            matched.append(dict(msg=int(msg),budget=b,model=m,n=len(x),aug=x.aug.mean(),r2=x.r2.mean()))
    pd.DataFrame(matched).to_csv(out/'matched_models.csv',index=False)


if __name__=='__main__':
    main(Path(sys.argv[1]))
