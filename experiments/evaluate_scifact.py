#!/usr/bin/env python3
"""004C: offline evaluation of the frozen NFCorpus coverage policy on SciFact.
Run from the research repository; reuse 004B artifacts and 001/003 helpers.
"""
import argparse
import hashlib
import json
import math
import random
import statistics
import subprocess
from pathlib import Path

from experiment import (REVISION, DEPTH, RRF_K, METRICS, require, digest,
                        read_run, read_qrels, rrf, write_run, evaluate,
                        write_csv, bootstrap_ci, quantile)
from lexical_coverage_probe import coverage

FROZEN_COMMIT = 'ef52029fc5489fe8b451224bc5707933173e5c83'
SEED = 20261219
DRAWS = 5000


def normalize(q):
    return ' '.join(q.casefold().split())


def route(hits, cov, query, policy):
    if hits < 2:
        return True
    require(cov is not None and math.isfinite(cov) and 0 <= cov <= 1 + 1e-12,
            'Invalid coverage')
    key = (round(cov, policy['coverage_precision']),
           hashlib.sha256(f"{policy['seed']}:{normalize(query)}".encode()).hexdigest())
    return key <= (policy['coverage_threshold'], policy['hash_cutoff'])


def matched_reference(bm, hybrid, adaptive, fallback, chosen):
    n = len(bm)
    mandatory = [i for i in range(n) if fallback[i]]
    eligible = [i for i in range(n) if not fallback[i]]
    require(all(chosen[i] for i in mandatory), 'Mandatory fallback skipped')
    k = sum(chosen) - len(mandatory)
    require(0 <= k <= len(eligible), 'Invalid matched budget')
    gains = [h-b for b,h in zip(bm, hybrid)]
    fixed = sum(bm) + sum(gains[i] for i in mandatory)
    expected = (fixed + (k * statistics.mean(gains[i] for i in eligible) if eligible else 0))/n
    rng = random.Random(SEED)
    draws = [(fixed + sum(gains[i] for i in rng.sample(eligible, k)))/n for _ in range(DRAWS)]
    actual = statistics.mean(adaptive)
    oracle = (fixed + sum(sorted((gains[i] for i in eligible), reverse=True)[:k]))/n
    return {'mandatory_calls': len(mandatory), 'discretionary_calls': k,
            'expected_ndcg10': expected,
            'central_95pct_random_allocation_range': [quantile(draws, .025), quantile(draws, .975)],
            'random_fraction_at_least_as_good': sum(x >= actual - 1e-12 for x in draws)/DRAWS,
            'adaptive_minus_random_expected': actual-expected,
            'fallback_aware_exact_budget_oracle_ndcg10': oracle}


def self_test():
    p = {'coverage_precision': 12, 'seed': SEED, 'coverage_threshold': 1., 'hash_cutoff': '0'*64}
    assert route(0, None, 'q', p)
    assert route(2, .8, 'q', p)
    assert not route(2, 1., 'q', p)
    p['hash_cutoff'] = 'f'*64
    assert route(2, 1., 'q', p)
    assert coverage(['x','x','y'], {'x'}, {'x': 2, 'y': 2}, 10) == .5
    r = matched_reference([0., .2, .4], [.6,.8,.2], [.6,.8,.4], [True,False,False], [True,True,False])
    assert math.isclose(r['expected_ndcg10'], (0.6+.2+.4+.2)/3)
    assert math.isclose(r['fallback_aware_exact_budget_oracle_ndcg10'], .6)
    print('PASS: frozen routing, tie handling, lexical coverage, fair random and oracle checks')


def main(args):
    project = Path(__file__).resolve().parents[1]
    root, work, out = (p.resolve() for p in (args.pyserini_root, args.work, args.output))
    policy_path = project/'configs/coverage-policy-v1.json'
    original = subprocess.check_output(['git','-C',str(project),'show',FROZEN_COMMIT+':configs/coverage-policy-v1.json'])
    require(policy_path.read_bytes() == original, 'Frozen policy changed; stop')
    policy = json.loads(original)
    require(policy['seed']==SEED and policy['rrf_k']==RRF_K and policy['retrieval_depth']==DEPTH,
            'Frozen configuration incompatible with evaluation')
    rev = subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    require(rev == REVISION and (work/'pyserini-revision.txt').read_text().strip()==rev,
            'Pyserini revision mismatch')
    code_rev = subprocess.check_output(['git','-C',str(project),'rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','-C',str(project),'diff','--exit-code','HEAD','--','experiments','configs'],check=True)
    subprocess.run(['git','-C',str(project),'ls-files','--error-unmatch','experiments/evaluate_scifact.py'],check=True)
    subprocess.run(['shasum','-a','256','-c','checksums.sha256'],cwd=work,check=True)
    require(not out.exists(), f'Output already exists: {out}; use a fresh path')
    jars = list((root/'pyserini/resources/jars').glob('anserini-*-fatjar.jar'))
    require(len(jars)==1, 'Expected one Anserini fat JAR')
    jar = jars[0]
    dataset = work/'scifact'
    queries = {}
    with (dataset/'queries.tsv').open() as f:
        for line in f:
            q, text = line.rstrip('\n').split('\t',1)
            require(q not in queries and bool(text.strip()), 'Duplicate/empty query')
            queries[q] = text
    corpus_ids = set()
    with (dataset/'corpus.jsonl').open() as f:
        for line in f:
            d = str(json.loads(line)['_id'])
            require(d not in corpus_ids, 'Duplicate corpus ID')
            corpus_ids.add(d)
    require(len(queries)==1109 and len(corpus_ids)==5183, 'Unexpected SciFact size')
    sparse = read_run(work/'runs/bm25.scifact.trec', set(queries))
    dense = read_run(work/'runs/bge.scifact.trec', set(queries))
    require(set(dense)==set(queries) and all(len(h)==DEPTH for h in dense.values()), 'Incomplete dense runs')
    require(all(d in corpus_ids for groups in (sparse,dense) for hits in groups.values() for _,d,_ in hits), 'Unknown run document')

    # Route all queries using sparse data only, before opening test judgments.
    import pyserini
    from pyserini.index.lucene import LuceneIndexReader
    require(Path(pyserini.__file__).resolve().is_relative_to(root), 'Wrong Pyserini checkout imported')
    reader = LuceneIndexReader(str(work/'indexes/lucene.scifact'))
    n = int(reader.stats()['documents'])
    require(n==5183, 'Incorrect index')
    df = {t.term:int(t.df) for t in reader.terms()}
    require(bool(df), 'Empty index vocabulary')
    cache = {}
    decisions = {}
    print('Applying frozen policy before reading test judgments...',flush=True)
    for q,text in sorted(queries.items()):
        hits = sparse.get(q,[])
        cov = None
        if len(hits)>=2:
            docid = hits[0][1]
            if docid not in cache:
                vector = reader.get_document_vector(docid)
                require(bool(vector), f'Missing document vector: {docid}')
                cache[docid] = set(vector)
            cov = coverage(reader.analyze(text), cache[docid], df, n)
        decisions[q] = {'qid':q,'bm25_hits':len(hits),'coverage':cov,
                        'call_dense':int(route(len(hits),cov,text,policy))}
    out.mkdir(parents=True)
    write_csv(out/'all_query_decisions.csv',list(decisions.values()))
    decision_hash = digest(out/'all_query_decisions.csv')

    # Evaluation starts only after routing decisions are persisted.
    qrels = out/'test.qrels'
    qids, pairs = read_qrels(dataset/'qrels/test.tsv',qrels)
    require(len(qids)==300 and set(qids)<=queries.keys(), 'Unexpected test query IDs')
    with qrels.open() as f:
        require(all(l.split()[2] in corpus_ids for l in f), 'Qrels reference unknown documents')
    chosen = [bool(decisions[q]['call_dense']) for q in qids]
    fallback = [decisions[q]['bm25_hits']<2 for q in qids]
    calls = sum(chosen)
    fusion = {q:rrf(sparse.get(q,[]),dense[q]) for q in qids}
    adaptive = {q:fusion[q] if use else sparse.get(q,[]) for q,use in zip(qids,chosen)}
    systems = {'bm25':sparse,'bge':dense,'rrf':fusion,'adaptive':adaptive}
    metrics = {}; summary = []
    for name,group in systems.items():
        run = out/f'test.{name}.trec'
        write_run(run,qids,group,name)
        print('Evaluating:',name,flush=True)
        m = evaluate(jar,qrels,run,qids,root)
        metrics[name] = m
        count = 0 if name=='bm25' else calls if name=='adaptive' else len(qids)
        summary.append({'system':name,'queries':len(qids),'dense_calls':count,'dense_rate':count/len(qids),
                        **{k:v['mean'] for k,v in m.items()}})
    rows = []
    for q,use in zip(qids,chosen):
        row = dict(decisions[q])
        for name,m in metrics.items():
            for metric,v in m.items(): row[f'{name}_{metric}']=v['per_query'][q]
        for metric in METRICS.values():
            require(abs(row[f'adaptive_{metric}']-row[f'{"rrf" if use else "bm25"}_{metric}'])<=.00011,
                    f'Adaptive replay mismatch: {q} {metric}')
        rows.append(row)
    write_csv(out/'test_per_query.csv',rows)
    write_csv(out/'summary.csv',summary)
    bm, bge, hybrid, ad = ([r[f'{name}_ndcg_cut_10'] for r in rows] for name in ('bm25','bge','rrf','adaptive'))
    diffs = [a-h for a,h in zip(ad,hybrid)]
    delta = statistics.mean(diffs)
    ci = bootstrap_ci(diffs)
    reduction = 1-calls/len(qids)
    fair = matched_reference(bm,hybrid,ad,fallback,chosen)
    report = {'experiment':'004C','dataset':'BEIR SciFact test','research_revision':code_rev,
              'baseline_revision':(work/'research-revision.txt').read_text().strip(),
              'pyserini_revision':rev,'policy_commit':FROZEN_COMMIT,'policy_sha256':digest(policy_path),
              'all_query_decisions_sha256':decision_hash,'input_checksums':(work/'checksums.sha256').read_text().splitlines(),
              'test_qrels_sha256':digest(dataset/'qrels/test.tsv'),'jar_sha256':digest(jar),
              'queries':len(qids),'qrel_pairs':pairs,'index_documents':n,'distinct_terms':len(df),
              'dense_calls':calls,'dense_call_reduction':reduction,
              'coverage_one_eligible_test':sum(not f and round(decisions[q]['coverage'],12)==1. for q,f in zip(qids,fallback)),
              'delta_ndcg10_vs_rrf':delta,'paired_bootstrap_95pct_ci_vs_rrf':ci,
              'delta_ndcg10_vs_bge':statistics.mean(a-b for a,b in zip(ad,bge)),
              'paired_bootstrap_95pct_ci_vs_bge':bootstrap_ci([a-b for a,b in zip(ad,bge)]),
              'point_targets_met':reduction>=.25 and delta>=-.02,
              'noninferiority_ci_criterion_met':ci[0]>-.02,
              'fallback_aware_random':fair,'seed':SEED,'random_draws':DRAWS,'bootstrap_resamples':2000,
              'limitations':['Offline replay of precomputed rankings; no measured latency savings.',
                             'Bootstrap uses rounded trec_eval values and treats queries as sampling units.',
                             'Random allocation range is conditional on the realized test budget, not a generalization confidence interval.',
                             'Hindsight oracle uses test relevance judgments; not deployable.',
                             'Single independent corpus does not establish universal generalization.']}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print((out/'summary.csv').read_text());print(json.dumps(report,indent=2))
    print(f'PASS: SciFact evaluation saved to {out}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--pyserini-root',type=Path)
    parser.add_argument('--work',type=Path,default=Path('results/experiment-004/scifact-baselines'))
    parser.add_argument('--output',type=Path,default=Path('results/experiment-004/scifact-evaluation'))
    args=parser.parse_args()
    if args.self_test: self_test()
    else:
        if args.pyserini_root is None: parser.error('--pyserini-root required')
        main(args)
