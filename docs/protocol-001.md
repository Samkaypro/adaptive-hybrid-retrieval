# Sparse-first adaptive hybrid retrieval: NFCorpus pilot

## Research question
Can a simple, post-BM25 score-gap routing rule retain early-ranking effectiveness while reducing how often dense retrieval would be invoked relative to always-on BM25+BGE reciprocal rank fusion?

## Protocol (freeze before running)
- Use the existing Pyserini revision `3e71c1dbfd3f85238508d01ffd340c4586600def` and its previously generated local NFCorpus runs. No downloads, encoding or new dependencies.
- Use 324 development queries to select a threshold, then evaluate once on 323 test queries. The baseline test aggregates are already known; the test is not a pristine, unseen benchmark for the overall research direction. Do not tune the threshold or select alternative features from the test results.
- Full hybrid: combine the first 1,000 available BM25 and BGE ranks with RRF(k=60), retain at most 1,000 results. Fusion uses stored ranks and lexicographic ascending docids for ties; output TREC scores are unique rank surrogates, not the original fusion scores. Baseline TREC scores are preserved for official evaluation.
- Router: normalized top-two BM25 gap = (score1-score2)/max(abs(score1),1e-12). If fewer than two hits, use zero. Call BGE and fuse when the gap is <= threshold; otherwise return the original BM25 ranking.
- Fit: enumerate development score gaps plus a no-call threshold, maximize development nDCG@10 subject to <=75% dense calls, break ties toward fewer calls. Freeze the resulting threshold before test evaluation. Ties can prevent using exactly 75% of calls. The test call rate can differ from development.
- Evaluate BM25, BGE, always-on RRF and adaptive RRF using the same Anserini Java trec_eval entry point used by the pinned Pyserini wrapper. Compare adaptive nDCG to expected random routing at the same realized test call count; report a hindsight oracle (unconstrained and matched budget) as diagnostic ceilings only.
- Primary endpoint: test nDCG@10 difference (adaptive minus full RRF), paired with dense invocation rate. Exploratory target: >=25% fewer calls and <=0.02 absolute nDCG loss. Report the point estimate and 95% paired query-bootstrap interval, 2,000 resamples, fixed seed 20261219. Also report Recall@100/1000. The random allocation interval is a distribution of simulated allocations, not a confidence interval.
- Input hashes, frozen policy, per-query metrics, aggregate metrics, output run files and limitations are saved. Report negative results without changing the target after inspection.

## Run
On the Mac in the existing environment, from the extracted project folder:

```bash
conda activate pyserini
bash scripts/run.sh
```

Optional explicit paths:

```bash
bash scripts/run.sh "$HOME/Desktop/Development/Work/masters/pyserini" "results/pilot-01"
```

The output directory must not exist. The script reads inputs from the pinned experimental directory; it does not write to the Anserini or Pyserini repositories. On reruns select a fresh output directory. If a baseline check fails, investigate before accepting the report. No need to reinstall or re-encode.

## Outputs
- `summary.csv`: four retrieval strategies on each split, including dense call rates.
- `frozen_policy.json`: threshold and development-only selection details.
- `dev_thresholds.csv`: development candidate thresholds and metrics.
- `test_per_query.csv` / `dev_per_query.csv`: query text, routing decision, BM25 score gap and official metrics by query.
- `report.json`: input SHA-256 hashes, split validation, test effect, uncertainty, matched-budget random reference and oracle ceilings.
- `*.trec`, `*.qrels`: derived evaluation inputs for reproducibility.

## Limitations
This is an offline replay of precomputed rankings, not a measured runtime or energy experiment. Real latency depends on model loading, query encoding, batching, indexing, concurrency and sequential/parallel scheduling; call count is a resource proxy only. The gap is a heuristic, not calibrated confidence. Bootstrap resamples test queries conditional on the fitted threshold and uses trec_eval's rounded per-query outputs. Query-text overlaps, if present, are flagged. One corpus and a single model pair do not establish generalization. This pilot is not a novel algorithm or a reproduction of the prior classifier paper.

## Reading
- Arabzadeh, Yan, Clarke (2021), Predicting Efficiency/Effectiveness Trade-offs for Dense vs. Sparse Retrieval Strategy Selection: https://arxiv.org/abs/2109.10739
- Cormack, Clarke, Buettcher (2009), Reciprocal Rank Fusion: https://doi.org/10.1145/1571941.1572114
- Thakur et al. (2021), BEIR: https://arxiv.org/abs/2104.08663
- Kamalloo et al. (2023), Resources for Brewing BEIR: https://arxiv.org/abs/2306.07471
