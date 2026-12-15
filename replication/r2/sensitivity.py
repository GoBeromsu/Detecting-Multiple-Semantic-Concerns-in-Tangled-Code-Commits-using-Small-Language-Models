"""Supplement, not replacement, for the original RQ1–4 analysis."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from validate import CELLS, MODELS, HERE, TEST, sha


def analyze(raw, output):
    output.mkdir(exist_ok=True, parents=True)
    test = pd.read_csv(TEST, keep_default_na=False)
    ids = {sha(s): i for i, s in enumerate(test.shas)}
    headers = pd.read_csv(HERE / 'boundaries.csv')
    clipped = set(headers.loc[headers.newly_missing > 0, 'test_row'])
    assert len(clipped) == 8
    inputs = pd.read_csv(HERE / 'inputs.csv')
    errors, coverage, times = {}, [], []
    for model in MODELS:
        dirs = sorted(p.parent for p in (raw/model).glob('*/run_identity.json'))
        for msg, b in CELLS:
            k = b if msg else 0
            block = pd.DataFrame(index=test.index)
            for rep, d in enumerate(dirs, 1):
                frame = pd.read_csv(d/f'msg{int(msg)}/{b}_zs.csv')
                frame['id'] = frame.shas.map(lambda x: ids[sha(x)])
                frame['rep'] = rep
                frame['first'] = (frame.id == 0) & (not msg)
                block[rep] = (frame.set_index('id').hamming_loss*7).round().astype(int)
                if model == MODELS[-1]:
                    times.append(frame[['id','rep','first','inference_time','with_message','context_len','concern_count']])
            assert block.shape==(350,3)
            errors[model,k] = block.mean(axis=1)
            coverage.append(dict(model=model, condition=k, valid=int(block.count().sum()),
                missing=int(block.isna().sum().sum()), complete_commits=int(block.notna().all(axis=1).sum()),
                variable_commits=int((block.nunique(axis=1)>1).sum()),
                available_hl=block.mean(axis=1).mean()/7,
                complete_hl=block.dropna().mean(axis=1).mean()/7,
                empty_prediction_hl=block.T.fillna(test.concern_count).to_numpy().mean()/7,
                lower_bound=block.fillna(0).to_numpy().mean()/7,
                upper_bound=block.fillna(7).to_numpy().mean()/7))
    pd.DataFrame(coverage).to_csv(output/'coverage.csv',index=False)
    shared = pd.DataFrame(errors).dropna().index
    comparisons=[]
    rng=np.random.default_rng(20261216)
    def paired(rq, a, b, scope, allowed):
        diff=(errors[a]-errors[b]).loc[allowed].dropna()
        # Mean error counts have denominators 1, 2 or 3. Preserve exact ties.
        integer=np.rint(diff.to_numpy()*6).astype(int)
        assert np.allclose(diff*6,integer)
        p=wilcoxon(integer, zero_method='wilcox', alternative='two-sided', method='approx').pvalue if np.any(integer) else 1.
        byrepo=(diff/7).groupby(test.repo.loc[diff.index]).agg(['sum','size'])
        idx=rng.integers(0,len(byrepo),size=(20000,len(byrepo)))
        boot=byrepo['sum'].to_numpy()[idx].sum(axis=1)/byrepo['size'].to_numpy()[idx].sum(axis=1)
        lo,hi=np.quantile(boot,[.025,.975])
        comparisons.append(dict(rq=rq,scope=scope,left=a[0],left_budget=a[1],right=b[0],right_budget=b[1],
            n=len(diff), nonzero=int(np.count_nonzero(integer)),repositories=len(byrepo),delta_hl=diff.mean()/7,
            cluster_low=lo,cluster_high=hi,p_unadjusted=p))
    for a,b in combinations(MODELS,2):
        for count in range(1,6):
            paired('RQ1',(a,12288),(b,12288),f'concerns={count}',test.index[test.concern_count==count])
        for msg,budget in CELLS:
            if msg: paired('RQ3-models',(a,budget),(b,budget),'pairwise',test.index)
    for m in MODELS:
        paired('RQ2',(m,0),(m,12288),'off-minus-on',test.index)
        for b in [1024,2048,4096,8192]:
            cut=inputs.query('with_message == 1 and budget == @b and truncated == 1').test_row
            for tag,subset in [('all',test.index),('exclude-eight',test.index.difference(list(clipped))),('common',shared),('truncated',cut)]:
                paired('RQ3-'+tag,(m,b),(m,12288),tag,subset)
    pairs=pd.DataFrame(comparisons)
    for _,g in pairs.groupby('rq'):
        ordered=g.p_unadjusted.sort_values()
        pairs.loc[ordered.index,'p_holm']=(ordered*np.arange(len(g),0,-1)).cummax().clip(upper=1)
    pairs.to_csv(output/'paired.csv', index=False)
    ft=pd.concat(times,ignore_index=True)
    latency=[]
    for key,df in [('concern_count',ft[(ft.context_len==12288)&ft.with_message]),('with_message',ft[ft.context_len==12288]),('context_len',ft[ft.with_message])]:
        low,high=df.inference_time.quantile([.25,.75]); radius=1.5*(high-low)
        for treatment,rows in [('all',df),('pooled-IQR',df[df.inference_time.between(low-radius,high+radius)]),('without-first-request',df[~df['first']])]:
            for group,part in rows.groupby(key):
                latency.append(dict(factor=key, treatment=treatment, value=group, n=len(part),
                    mean_seconds=part.inference_time.mean(),median_seconds=part.inference_time.median(),
                    overall_pearson_r=rows.inference_time.corr(rows[key].astype(float))))
    pd.DataFrame(latency).to_csv(output/'latency.csv',index=False)
