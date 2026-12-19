#!/usr/bin/env python3
"""Offline sparse-first adaptive hybrid retrieval pilot on NFCorpus.
Uses existing TREC runs and the trec_eval executable bundled in Anserini.
No model inference, installation, network access, or repository modification.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

REVISION = '3e71c1dbfd3f85238508d01ffd340c4586600def'
RRF_K, DEPTH, SEED, DRAWS = 60, 1000, 20261219, 2000
BUDGET, LOSS = 0.75, 0.02
METRICS = {'ndcg_cut.10': 'ndcg_cut_10', 'recall.100': 'recall_100', 'recall.1000': 'recall_1000'}
EXPECTED = {'bm25': [0.3218, 0.2457, 0.3704], 'bge': [0.3808, 0.3441, 0.6669]}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_csv(path, rows):
    require(bool(rows), f'No rows for {path}')
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_qrels(src, dest):
    ids, pairs = set(), set()
    with src.open(newline='') as f, dest.open('w') as out:
        reader = csv.DictReader(f, delimiter='\t')
        require(set(reader.fieldnames or []) == {'query-id', 'corpus-id', 'score'}, f'Unexpected qrels header: {src}')
        for row in reader:
            q, d, rel = row['query-id'], row['corpus-id'], int(row['score'])
            require((q, d) not in pairs, f'Duplicate qrel {q}/{d}')
            require(q and d and rel >= 0, f'Invalid qrel {row}')
            pairs.add((q, d)); ids.add(q)
            out.write(f'{q} Q0 {d} {rel}\n')
    return sorted(ids), len(pairs)


def read_run(path, wanted):
    groups = defaultdict(list)
    with path.open() as f:
        for n, line in enumerate(f, 1):
            fields = line.split()
            require(len(fields) == 6, f'{path}:{n}: expected six TREC columns')
            q, _, doc, rank, score, _ = fields
            if q not in wanted:
                continue
            rank, score = int(rank), float(score)
            require(rank >= 1 and math.isfinite(score), f'Invalid rank/score: {path}:{n}')
            groups[q].append((rank, doc, score))
    for q, hits in groups.items():
        hits.sort()
        require([h[0] for h in hits] == list(range(1, len(hits) + 1)), f'Non-contiguous ranks: {path} {q}')
        require(len({h[1] for h in hits}) == len(hits), f'Duplicate documents: {path} {q}')
        require(len(hits) <= DEPTH, f'Unexpected depth: {path} {q}')
        require(all(a[2] >= b[2] - 1e-7 for a,b in zip(hits,hits[1:])), f'Non-monotonic scores: {path} {q}')
    return dict(groups)


def rrf(sparse, dense):
    scores = defaultdict(float)
    for hits in (sparse, dense):
        for rank, doc, _ in hits:
            scores[doc] += 1 / (RRF_K + rank)
    ranked = sorted(scores, key=lambda d: (-scores[d], d))[:DEPTH]
    # Unique monotone surrogate scores preserve the fused order in trec_eval.
    # They are not the raw RRF scores; ties are broken by ascending docid.
    return [(i, d, float(DEPTH + 1 - i)) for i, d in enumerate(ranked, 1)]


def gap(hits):
    if len(hits) < 2:
        return 0.0
    a, b = hits[0][2], hits[1][2]
    return max(0.0, (a-b)/max(abs(a), 1e-12))


def write_run(path, qids, groups, tag):
    with path.open('w') as f:
        for q in qids:
            for rank, doc, score in groups.get(q, []):
                f.write(f'{q} Q0 {doc} {rank} {score:.17g} {tag}\n')
    require(path.stat().st_size > 0, f'Empty run: {path}')


def evaluate(jar, qrels, run, qids, root):
    result = {}
    for flag, metric in METRICS.items():
        cmd = ['java', '-cp', str(jar), 'trec_eval', '-c', '-q', '-m', flag, str(qrels), str(run)]
        proc = subprocess.run(cmd, cwd=root, text=True, capture_output=True, check=True)
        vals = {}
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[0] == metric:
                vals[parts[1]] = float(parts[2])
        require('all' in vals, f'Missing {metric} for {run}: {proc.stdout}\n{proc.stderr}')
        agg = vals.pop('all')
        require(not (set(vals)-set(qids)), f'Unexpected qids in {metric} output')
        # -c counts missing queries as zero. Explicitly check aggregate agreement.
        vals = {q: vals.get(q, 0.0) for q in qids}
        require(abs(statistics.mean(vals.values())-agg) <= 0.00011, f'Per-query/aggregate mismatch: {metric} {run}')
        require(all(math.isfinite(v) and 0 <= v <= 1.0001 for v in vals.values()), f'Invalid metric {metric}')
        result[metric] = {'mean': agg, 'per_query': vals}
    return result


def avg(vals):
    return statistics.mean(vals)


def select_threshold(qids, gaps, bm, full):
    # Candidate thresholds are defined using development features only.
    # Pick max dev nDCG under 75% call budget; break ties with fewer calls.
    rows = []
    for t in sorted({-1.0, *[gaps[q] for q in qids]}):
        calls = sum(gaps[q] <= t for q in qids)
        quality = avg(full[q] if gaps[q] <= t else bm[q] for q in qids)
        rows.append({'threshold': t, 'dense_calls': calls, 'dense_rate': calls/len(qids), 'ndcg10': quality, 'feasible': calls/len(qids) <= BUDGET})
    best = max((r for r in rows if r['feasible']), key=lambda r: (r['ndcg10'], -r['dense_calls'], -r['threshold']))
    return best, rows


def quantile(seq, p):
    seq = sorted(seq); pos = (len(seq)-1)*p; lo = int(pos); hi = min(lo+1,len(seq)-1)
    return seq[lo]+(seq[hi]-seq[lo])*(pos-lo)


def bootstrap_ci(diffs):
    rng = random.Random(SEED)
    means = [avg(rng.choices(diffs, k=len(diffs))) for _ in range(DRAWS)]
    return [quantile(means, .025), quantile(means, .975)]


def random_reference(bm, full, n_calls):
    rng = random.Random(SEED)
    gains = [f-b for b,f in zip(bm,full)]; n = len(gains)
    base = avg(bm)
    draws = [base + sum(gains[i] for i in rng.sample(range(n), n_calls))/n for _ in range(DRAWS)]
    return {'expected_ndcg10': base + (n_calls/n)*avg(gains), 'central_95pct_random_draw_range': [quantile(draws,.025), quantile(draws,.975)]}


def self_test():
    a = [(1,'A',4.0),(2,'B',2.0)]; b = [(1,'B',.8),(2,'C',.7)]
    assert [x[1] for x in rrf(a,b)] == ['B','A','C']
    assert gap(a) == .5 and gap([]) == 0 and gap([(1,'A',0.)]) == 0
    q = ['a','b','c','d']; g = dict(zip(q,[.0,.1,.2,.3])); bm = dict.fromkeys(q,.4); full = dict(zip(q,[.8,.7,.6,.0]))
    best, _ = select_threshold(q,g,bm,full)
    assert best['threshold'] == .2 and best['dense_calls'] == 3
    assert bootstrap_ci([.1]*5) == [.1,.1]
    assert math.isclose(random_reference([0.,1.],[1.,0.],1)['expected_ndcg10'],.5)
    print('PASS: fusion, score gap, development-only threshold selection, bootstrap and random baseline self-tests')


def main(root, out):
    root = root.resolve(); out = out.resolve()
    require(not out.exists(), f'Output exists: {out}. Use a new directory to preserve prior results.')
    rev = subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'], text=True).strip()
    require(rev == REVISION, f'Expected pinned experiment {REVISION}; found {rev}')
    jars = list((root/'pyserini/resources/jars').glob('anserini-*-fatjar.jar'))
    require(len(jars)==1, f'Expected one Anserini fatjar, found {jars}')
    jar = jars[0].resolve()
    dataset = root/'collections/nfcorpus'
    inputs = {'bm25':root/'runs/run.beir-bm25.nfcorpus.txt', 'bge':root/'runs/run.beir.bge-base-en-v1.5.nfcorpus.txt', 'dev_qrels':dataset/'qrels/dev.tsv', 'test_qrels':dataset/'qrels/test.tsv', 'queries':dataset/'queries.jsonl', 'corpus':dataset/'corpus.jsonl', 'jar':jar}
    for name,p in inputs.items(): require(p.is_file() and p.stat().st_size>0, f'Missing/empty {name}: {p}')
    out.mkdir(parents=True)
    print('Validating input files and hashing for reproducibility...', flush=True)
    hashes = {name:{'path':str(p),'sha256':digest(p)} for name,p in inputs.items()}
    splits = {}; qrel_counts = {}
    for split,expected in [('dev',324),('test',323)]:
        splits[split],qrel_counts[split]=read_qrels(inputs[f'{split}_qrels'],out/f'{split}.qrels')
        require(len(splits[split])==expected, f'Expected {expected} {split} queries, got {len(splits[split])}')
    require(not (set(splits['dev'])&set(splits['test'])), 'Overlapping dev/test query IDs')
    wanted = set(splits['dev'])|set(splits['test'])
    queries = {}
    with inputs['queries'].open() as f:
        for line in f:
            obj=json.loads(line); require(obj['_id'] not in queries, 'Duplicate query ID'); queries[obj['_id']]=obj['text']
    require(len(queries)==3237 and wanted<=queries.keys(), 'Unexpected query count or missing query text')
    norm = lambda q:' '.join(queries[q].casefold().split())
    overlap = sorted({norm(q) for q in splits['dev']} & {norm(q) for q in splits['test']})
    if overlap: print(f'WARNING: {len(overlap)} normalized query texts overlap across splits; interpret accordingly.')
    corpus_ids=set()
    with inputs['corpus'].open() as f:
        for line in f:
            d=json.loads(line)['_id']; require(d not in corpus_ids,'Duplicate corpus docid'); corpus_ids.add(d)
    require(len(corpus_ids)==3633, 'Unexpected corpus size')
    for split in splits:
        with (out/f'{split}.qrels').open() as f:
            require(all(line.split()[2] in corpus_ids for line in f),'Qrels reference unknown corpus documents')
    print('Loading saved BM25 and BGE rankings...',flush=True)
    sparse=read_run(inputs['bm25'],wanted); dense=read_run(inputs['bge'],wanted)
    require(wanted <= dense.keys(), 'Missing BGE rankings for one or more evaluation queries')
    require(all(len(dense[q])==DEPTH for q in wanted),'BGE depth differs from 1000')
    for groups in (sparse,dense):
        require(all(d in corpus_ids for hits in groups.values() for _,d,_ in hits),'Run references unknown documents')
    fusion={q:rrf(sparse.get(q,[]),dense[q]) for q in wanted}
    gaps={q:gap(sparse.get(q,[])) for q in wanted}
    systems={'bm25':sparse,'bge':dense,'rrf':fusion}
    metrics={}; summaries=[]; threshold=None; fit=None
    for split in ('dev','test'):
        qids=splits[split]; qrels=out/f'{split}.qrels'; metrics[split]={}
        # Development is completed and threshold saved before test evaluation.
        for name,groups in systems.items():
            path=out/f'{split}.{name}.trec'; write_run(path,qids,groups,name)
            print(f'Evaluating {split}: {name}',flush=True)
            metrics[split][name]=evaluate(jar,qrels,path,qids,root)
        if split=='dev':
            fit,grid=select_threshold(qids,gaps,metrics[split]['bm25']['ndcg_cut_10']['per_query'],metrics[split]['rrf']['ndcg_cut_10']['per_query'])
            threshold=fit['threshold']; write_csv(out/'dev_thresholds.csv',grid)
            (out/'frozen_policy.json').write_text(json.dumps({'threshold':threshold,'development_selection':fit,'rrf_k':RRF_K,'max_depth':DEPTH,'development_budget':BUDGET,'test_loss_target':LOSS,'rule':'Call BGE and fuse iff normalized BM25 top-two score gap <= threshold'},indent=2)+'\n')
            print(f'Frozen policy: {fit}',flush=True)
        else:
            for name,expected in EXPECTED.items():
                for metric,e in zip(METRICS.values(),expected):
                    actual=metrics[split][name][metric]['mean']
                    require(abs(actual-e)<0.00005,f'Baseline mismatch {name} {metric}: {actual} vs {e}. Investigate before using results.')
        chosen={q:gaps[q]<=threshold for q in qids}; calls=sum(chosen.values()); rate=calls/len(qids)
        adaptive={q:fusion[q] if chosen[q] else sparse.get(q,[]) for q in qids}
        path=out/f'{split}.adaptive.trec';write_run(path,qids,adaptive,'adaptive')
        print(f'Evaluating {split}: adaptive',flush=True)
        metrics[split]['adaptive']=evaluate(jar,qrels,path,qids,root)
        for name,m in metrics[split].items():
            row={'split':split,'system':name,'queries':len(qids),'dense_calls':0 if name=='bm25' else calls if name=='adaptive' else len(qids),'dense_rate':0 if name=='bm25' else rate if name=='adaptive' else 1.0}
            row.update({metric:v['mean'] for metric,v in m.items()});summaries.append(row)
        rows=[]
        for q in qids:
            row={'qid':q,'query':queries[q],'bm25_gap':gaps[q],'bm25_hits':len(sparse.get(q,[])),'call_dense':int(chosen[q])}
            for name,m in metrics[split].items():
                for metric,v in m.items(): row[f'{name}_{metric}']=v['per_query'][q]
            rows.append(row)
        write_csv(out/f'{split}_per_query.csv',rows)
        bm=[r['bm25_ndcg_cut_10'] for r in rows];full=[r['rrf_ndcg_cut_10'] for r in rows];ad=[r['adaptive_ndcg_cut_10'] for r in rows]
        require(all(abs(a-(f if chosen[q] else b))<=0.00011 for q,b,f,a in zip(qids,bm,full,ad)), 'Adaptive per-query metric does not match selected policy')
        if split=='test':
            random_ref=random_reference(bm,full,calls)
            oracle=avg(max(b,f) for b,f in zip(bm,full))
            # Oracle at exact same call budget (forced to use exactly calls queries).
            gains=sorted((f-b for b,f in zip(bm,full)),reverse=True)
            budget_oracle=avg(bm)+sum(gains[:calls])/len(qids)
            diffs=[a-f for a,f in zip(ad,full)]
            delta=metrics[split]['adaptive']['ndcg_cut_10']['mean']-metrics[split]['rrf']['ndcg_cut_10']['mean']
            ci=bootstrap_ci(diffs)
            test_summary={'dense_calls':calls,'queries':len(qids),'dense_call_reduction':1-rate,'delta_ndcg10_vs_always_hybrid':delta,'paired_bootstrap_95pct_ci':ci,'point_estimate_target_met':rate<=BUDGET and delta>=-LOSS-1e-12,'ci_lower_bound_above_loss_margin':ci[0]>=-LOSS,'random_matched_budget':random_ref,'adaptive_ndcg10':avg(ad),'adaptive_minus_random_expected':avg(ad)-random_ref['expected_ndcg10'],'oracle_unconstrained_ndcg10':oracle,'oracle_exact_matched_budget_ndcg10':budget_oracle,'bm25_vs_rrf_queries':{'bm25_better':sum(b>f for b,f in zip(bm,full)),'rrf_better':sum(f>b for b,f in zip(bm,full)),'tie_at_reported_precision':sum(b==f for b,f in zip(bm,full))}}
    write_csv(out/'summary.csv',summaries)
    manifest={'pyserini_revision':rev,'inputs':hashes,'dev_queries':len(splits['dev']),'test_queries':len(splits['test']),'qrel_counts':qrel_counts,'normalized_query_text_overlap':overlap,'missing_bm25_dev':len(set(splits['dev'])-sparse.keys()),'missing_bm25_test':len(set(splits['test'])-sparse.keys()),'seed':SEED,'resamples':DRAWS,'rrf_k':RRF_K,'depth':DEPTH,'test_summary':test_summary,'limitations':['Offline replay, dense invocation count is a proxy, not measured latency or energy.','NFCorpus only; test baseline aggregates were previously observed. No independent confirmation on a new dataset.','Bootstrap resamples test queries with frozen policy and uses rounded trec_eval per-query values.','Random reference is matched on realized test call count; its interval describes random allocations, not a confidence interval.','Oracle uses test labels and is a hindsight bound only.']}
    (out/'report.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('\n===== SUMMARY =====')
    for row in summaries: print(row)
    print('\n===== TEST ROUTING RESULTS =====')
    print(json.dumps(test_summary,indent=2))
    print(f'\nPASS: completed experiment. Results: {out}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--pyserini-root',type=Path,default=Path.home()/'Desktop/Development/Work/masters/pyserini')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.self_test: self_test()
    else:
        require(args.output is not None,'Provide --output with a new directory')
        main(args.pyserini_root,args.output)
