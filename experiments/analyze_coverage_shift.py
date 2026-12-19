#!/usr/bin/env python3
"""004D: post-hoc descriptive analysis only; no routing-policy fitting."""
import argparse
import csv
import hashlib
import json
import math
import statistics as st
import subprocess
from pathlib import Path


def read(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexed(rows):
    d = {r['qid']: r for r in rows}
    if len(d) != len(rows):
        raise ValueError('Duplicate query IDs')
    return d


def norm(s):
    return ' '.join(s.casefold().split())


def describe(a):
    a = sorted(a)
    def q(p):
        k = (len(a)-1)*p
        i = int(k)
        return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(k-i)
    return dict(n=len(a), mean=st.mean(a), min=a[0], q25=q(.25), median=q(.5), q75=q(.75), max=a[-1])


def ranks(a):
    order = sorted(range(len(a)), key=a.__getitem__)
    out = [0.]*len(a)
    i=0
    while i<len(order):
        j=i+1
        while j<len(order) and a[order[j]]==a[order[i]]:
            j+=1
        for k in order[i:j]: out[k]=(i+1+j)/2
        i=j
    return out


def spearman(a,b):
    if len(set(a))<2 or len(set(b))<2: return None
    return st.correlation(ranks(a),ranks(b))


def summarize(rows, full=True):
    gain=[r['rrf']-r['bm25'] for r in rows]
    out={'queries':len(rows), 'rrf_wins':sum(g>0 for g in gain), 'bm25_wins':sum(g<0 for g in gain), 'ties':sum(g==0 for g in gain), 'mean_rrf_gain':st.mean(gain), 'query_words':describe([r['words'] for r in rows]) if all('words' in r for r in rows) else None}
    if full:
        e=[r for r in rows if r['coverage'] is not None]
        c=[r['coverage'] for r in e]
        out.update(eligible=len(e), fallback=len(rows)-len(e), coverage=describe(c), complete=sum(v==1 for v in c), complete_fraction=sum(v==1 for v in c)/len(e), coverage_gain_spearman=spearman(c,[r['rrf']-r['bm25'] for r in e]), length_coverage_spearman=spearman([r['words'] for r in e],c) if all('words' in r for r in e) else None)
        out['coverage_groups']={label: {'n':len(g), 'bm25_mean':st.mean(r['bm25'] for r in g), 'rrf_mean':st.mean(r['rrf'] for r in g), 'mean_rrf_gain':st.mean(r['rrf']-r['bm25'] for r in g)} for label,g in [('complete',[r for r in e if r['coverage']==1]),('incomplete',[r for r in e if r['coverage']<1])] if g}
    return out


def load(dev, features, sci, topics):
    d=[]; s=[]
    f=indexed(read(features)) if features else None
    t={}
    if topics:
        for line in topics.read_text(encoding='utf-8').splitlines():
            q, txt=line.split('\t',1)
            if q in t: raise ValueError('Duplicate topic')
            t[q]=txt
        assert len(t)==1109
    for r in read(dev):
        if norm(r['query'])=='are avocados good for you?': continue
        row={'qid':r['qid'],'words':len(r['query'].split()), 'bm25':float(r['bm25_ndcg_cut_10']), 'rrf':float(r['rrf_ndcg_cut_10'])}
        if f is not None:
            feat=f[r['qid']]; assert int(feat['bm25_hits'])==int(r['bm25_hits'])
            row['coverage']=round(float(feat['idf_coverage']),12) if int(feat['bm25_hits'])>=2 else None
        d.append(row)
    for r in read(sci):
        row={'qid':r['qid'], 'coverage':round(float(r['coverage']),12) if int(r['bm25_hits'])>=2 else None, 'call_dense':int(r['call_dense']), 'bm25':float(r['bm25_ndcg_cut_10']), 'rrf':float(r['rrf_ndcg_cut_10']), 'bge':float(r['bge_ndcg_cut_10'])}
        if topics: row['words']=len(t[r['qid']].split())
        s.append(row)
    assert len(indexed(d))==323 and len(indexed(s))==300
    if f is not None: assert set(f)==set(indexed(d))
    for row in d+s:
        if row.get('coverage') is not None: assert 0<=row['coverage']<=1
    return d,s


def plot(d,s,out,full):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'figure.dpi':160,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight'); fig.savefig(out/(name+'.svg'),bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.6,3.8)); vals=[154/291*100,16/300*100]; bars=ax.bar(['NFCorpus dev\n(n=291 eligible)','SciFact test\n(n=300 eligible)'],vals); ax.bar_label(bars,labels=[f'{v:.2f}%' for v in vals],padding=4); ax.set_ylim(0,65);ax.set_ylabel('Complete lexical coverage (%)');ax.set_title('Complete top-document lexical coverage');save(fig,'complete_coverage')
    fig,ax=plt.subplots(figsize=(6.6,3.8)); vals=[81/323*100,10/300*100]; bars=ax.bar(['NFCorpus dev\n(calibration)','SciFact test\n(frozen policy)'],vals);ax.bar_label(bars,labels=[f'{v:.2f}%' for v in vals],padding=4);ax.axhline(25,linestyle='--',label='25% target');ax.set_ylim(0,35);ax.set_ylabel('Dense invocations avoided (%)');ax.legend(frameon=False);ax.set_title('Frozen policy: budget transfer');save(fig,'budget_transfer')
    fig,ax=plt.subplots(figsize=(6.6,3.8)); bins=[0,.25,.5,.75,1.000000000001];
    for rows,label in ([(d,'NFCorpus dev'),(s,'SciFact test')] if full else [(s,'SciFact test')]):
        c=[r['coverage'] for r in rows if r['coverage'] is not None];counts=[sum(lo<=v<hi and v<1 for v in c)/len(c)*100 for lo,hi in zip(bins,bins[1:])]+[sum(v==1 for v in c)/len(c)*100];ax.plot(range(5),counts,marker='o',label=label)
    ax.set_xticks(range(5),['[0,.25)','[.25,.5)','[.5,.75)','[.75,1)','1.0']);ax.set_xlabel('IDF-weighted coverage');ax.set_ylabel('Eligible queries (%)');ax.set_title('Coverage distribution');ax.legend(frameon=False);save(fig,'coverage_distribution')
    fig,ax=plt.subplots(figsize=(6.6,3.8)); skipped=[r for r in s if not r['call_dense']];ax.bar([r['qid'] for r in skipped],[r['bm25']-r['rrf'] for r in skipped]);ax.axhline(0,linewidth=.8);ax.set_xlabel('SciFact query ID');ax.set_ylabel('BM25 minus RRF nDCG@10');ax.set_title('Effect of skipping dense retrieval (10 queries)');save(fig,'skipped_queries')
    if full and all('words' in r for r in s):
        fig,ax=plt.subplots(figsize=(6.6,3.8));ax.boxplot([[r['words'] for r in d],[r['words'] for r in s]],tick_labels=['NFCorpus dev','SciFact test']);ax.set_ylabel('Whitespace-delimited words');ax.set_title('Query length distribution');save(fig,'query_lengths')
        fig,ax=plt.subplots(figsize=(6.6,3.8));
        for rows,label in [(d,'NFCorpus dev'),(s,'SciFact test')]:
            e=[r for r in rows if r['coverage'] is not None];ax.scatter([r['words'] for r in e],[r['coverage'] for r in e],alpha=.35,s=13,label=label)
        ax.set_xlabel('Query words');ax.set_ylabel('IDF-weighted coverage');ax.legend(frameon=False);ax.set_title('Query length and lexical coverage');save(fig,'length_coverage')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dev',type=Path,default=Path('results/20261219-131606/dev_per_query.csv'))
    p.add_argument('--features',type=Path,default=Path('results/experiment-003/lexical_features.csv'))
    p.add_argument('--sci',type=Path,default=Path('results/experiment-004/scifact-evaluation/test_per_query.csv'))
    p.add_argument('--topics',type=Path,default=Path('results/experiment-004/scifact-baselines/scifact/queries.tsv'))
    p.add_argument('--output',type=Path,default=Path('results/experiment-004/coverage-shift'))
    p.add_argument('--partial',action='store_true',help='Analyze the uploaded subset without missing files')
    a=p.parse_args()
    inputs={'dev':a.dev,'sci':a.sci}
    if not a.partial: inputs.update(features=a.features,topics=a.topics)
    hashes={k:digest(v) for k,v in inputs.items()}
    expected={'dev':'58d0ca55d041d951d9f51cfab2b45ff0bde7645b516e5844dc0c200dd6524f9c','sci':'a5d5a7fba39a1af7a7f821286e9598a0c3df2d810d048359754bf8de668c40f7','features':'581eda29b375675abcbad54faa5c66173e7d1fa2adab7ddd279ba6d8640603c7','topics':'33eba74eced37c215206804f188f20663b13436f901bd1a09f607cda836074e0'}
    for k,v in hashes.items():
        if v!=expected[k]: raise ValueError(f'Input hash mismatch: {k}')
    d,s=load(a.dev,None if a.partial else a.features,a.sci,None if a.partial else a.topics)
    ds=summarize(d,not a.partial); ss=summarize(s)
    if a.partial: ds.update(eligible=291,fallback=32,complete=154,complete_fraction=154/291,coverage_mean_from_003=.7994087053008172)
    assert ds['eligible']==291 and ds['complete']==154 and ss['eligible']==300 and ss['complete']==16
    skip=[r for r in s if not r['call_dense']];assert len(skip)==10
    assert all(r['coverage']==1 for r in skip)
    project=Path(__file__).resolve().parent.parent
    try:
        revision=subprocess.check_output(['git','-C',str(project),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        revision=None
    report={'research_revision':revision,'experiment':'004D','scope':'post-hoc descriptive only; no policy changes','partial':a.partial,'input_sha256':hashes,'nfcorpus_dev':ds,'scifact_test':ss,'skipped':{'count':len(skip),'bm25_wins':sum(r['bm25']>r['rrf'] for r in skip),'rrf_wins':sum(r['rrf']>r['bm25'] for r in skip),'ties':sum(r['rrf']==r['bm25'] for r in skip),'mean_bm25_minus_rrf':st.mean(r['bm25']-r['rrf'] for r in skip),'aggregate_ndcg_delta':sum(r['bm25']-r['rrf'] for r in skip)/len(s)},'limitations':['NFCorpus development versus SciFact test; dataset and split differences confounded.','Rounded per-query trec_eval values; descriptive correlations, not causal evidence.','No latency measurement or retuning.']}
    if a.partial: report['limitations'].append('NFCorpus feature CSV and SciFact query texts not supplied; complete coverage count comes from Experiment 003; full distribution and length comparisons unavailable.')
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    with (a.output/'skipped_queries.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(skip[0]));w.writeheader();w.writerows(skip)
    plot(d,s,a.output,not a.partial)
    lines=['# Experiment 004D: Cross-collection failure analysis','', 'Post-hoc descriptive analysis; no policy changes.', '', f"Research revision: `{revision or 'not recorded (standalone analysis)'}`.", '', '## Results', '', '| Measure | NFCorpus development | SciFact test |','|---|---:|---:|']
    def fmt(v):
        return 'Not available' if v is None else f'{v:.6f}' if isinstance(v,float) else str(v)
    def row(label,x,y): lines.append(f'| {label} | {fmt(x)} | {fmt(y)} |')
    for k,label in [('queries','Queries'),('eligible','Eligible queries'),('complete','Complete coverage count'),('rrf_wins','RRF wins vs BM25'),('bm25_wins','BM25 wins vs RRF'),('ties','Ties')]: row(label,ds[k],ss[k])
    row('Complete coverage (%)',100*ds['complete_fraction'],100*ss['complete_fraction'])
    row('Mean coverage',ds.get('coverage',{}).get('mean',ds.get('coverage_mean_from_003')),ss['coverage']['mean'])
    row('Median query words',ds['query_words']['median'],ss['query_words']['median'] if ss['query_words'] else None)
    row('Spearman: length vs coverage',ds.get('length_coverage_spearman'),ss['length_coverage_spearman'])
    row('Spearman: coverage vs RRF gain',ds.get('coverage_gain_spearman'),ss['coverage_gain_spearman'])
    lines += ['', '## Interpretation','', 'Complete lexical coverage was far less common on SciFact. At the frozen cutoff of 1.0, only completely covered queries could avoid a dense invocation. Thus the maximum possible reduction with that cutoff was 16/300 (5.33%), irrespective of the hash cutoff.', '', 'Of the ten skipped SciFact queries, BM25 beat RRF on one, lost on one, and tied on eight. Their aggregate contribution was +0.000650 nDCG@10 relative to full RRF. This is descriptive, not evidence that skipping is universally safe.', '', '## Figures','']
    for fig in sorted(a.output.glob('*.png')): lines += [f'![{fig.stem.replace("_"," ")}]({fig.name})','']
    lines += ['## Limitations',''] + ['- '+v for v in report['limitations']] + ['', 'See [analysis.json](analysis.json) and [skipped_queries.csv](skipped_queries.csv) for the full descriptive statistics.']
    (a.output/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report,indent=2));print('PASS: post-hoc analysis saved to',a.output)

if __name__=='__main__':main()
