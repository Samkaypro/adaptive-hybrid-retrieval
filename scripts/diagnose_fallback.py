#!/usr/bin/env python3
"""Reproduce Experiment 001's post-hoc matched-fallback diagnostic."""
import argparse
import csv
import json
import random
import statistics
from pathlib import Path


def analyse(rows):
    hits = [int(r['bm25_hits']) for r in rows]
    bm = [float(r['bm25_ndcg_cut_10']) for r in rows]
    full = [float(r['rrf_ndcg_cut_10']) for r in rows]
    actual = [float(r['adaptive_ndcg_cut_10']) for r in rows]
    chosen = [bool(int(r['call_dense'])) for r in rows]
    gains = [f-b for b,f in zip(bm,full)]
    mandatory = [i for i,h in enumerate(hits) if h < 2]
    eligible = [i for i,h in enumerate(hits) if h >= 2]
    assert all(chosen[i] for i in mandatory)
    n = len(rows); k = sum(chosen) - len(mandatory)
    assert 0 <= k <= len(eligible)
    base = statistics.mean(bm)
    fixed = sum(gains[i] for i in mandatory)
    expected = base + (fixed + (k*statistics.mean(gains[i] for i in eligible) if eligible else 0))/n
    observed = statistics.mean(actual)
    rng = random.Random(20261219)
    draws = sorted(base + (fixed + sum(gains[i] for i in rng.sample(eligible,k)))/n for _ in range(10000))
    keep = [i for i,r in enumerate(rows) if ' '.join(r['query'].casefold().split()) != 'are avocados good for you?']
    groups = {}
    for name, ids in [('zero_hits',[i for i,h in enumerate(hits) if h == 0]), ('one_hit',[i for i,h in enumerate(hits) if h == 1]), ('eligible',eligible), ('called',[i for i,c in enumerate(chosen) if c]), ('skipped',[i for i,c in enumerate(chosen) if not c])]:
        groups[name] = {'queries':len(ids), 'mean_bm25':statistics.mean(bm[i] for i in ids) if ids else None, 'mean_rrf':statistics.mean(full[i] for i in ids) if ids else None, 'mean_gain':statistics.mean(gains[i] for i in ids) if ids else None}
    return {'queries':n,'dense_calls':sum(chosen),'fallback_calls':len(mandatory),'discretionary_calls':k,'adaptive_ndcg10':observed,'expected_random_ndcg10':expected,'adaptive_minus_random':observed-expected,'central_95pct_random_allocation_range':[draws[249],draws[9749]],'random_fraction_at_least_as_good':sum(v>=observed for v in draws)/len(draws),'groups':groups,'overlap_sensitivity':{'excluded':n-len(keep),'adaptive_ndcg10':statistics.mean(actual[i] for i in keep),'rrf_ndcg10':statistics.mean(full[i] for i in keep)}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('result_dir',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result={'scope':'post-hoc diagnostic of original dev/test replay; not a new evaluation','seed':20261219,'random_draws':10000}
    for split in ('dev','test'):
        with (a.result_dir/f'{split}_per_query.csv').open(newline='') as f:
            result[split]=analyse(list(csv.DictReader(f)))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
