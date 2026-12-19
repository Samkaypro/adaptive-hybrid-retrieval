# Experiment 004: Independent validation

Status: Completed on 2026-12-19.

## Research question

Does a fixed IDF-weighted lexical coverage routing policy
generalize from NFCorpus to SciFact?

## Motivation

Experiment 003 identified lexical coverage as a promising
but inconclusive routing feature. Repeated development
experiments cannot establish independent generalization.

## Hypothesis

The frozen policy will avoid at least 25% of dense
retrieval calls while losing no more than 0.02 absolute
nDCG@10 relative to always-on RRF.

## Calibration

- NFCorpus development features only.
- Exclude the previously identified overlapping query.
- Target a maximum development invocation rate of 75%.
- Mandatory fallback when BM25 retrieves fewer than two documents.
- Coverage computed from unique analyzed query terms.
- IDF calculated from collection document frequencies.
- Round coverage to twelve decimal places.
- Resolve tied scores using seeded SHA-256 query hashes.
- Do not use relevance judgments to choose the cutoff.

The calibration budget is not a guaranteed evaluation budget.

## Independent evaluation

Dataset: BEIR SciFact test.

Compare:

- BM25
- BGE-base-en-v1.5
- Always-on RRF
- Frozen coverage routing
- Fallback-aware matched-budget random routing
- Matched-budget hindsight oracle

Use RRF k=60 and retrieval depth 1000.

Keep the frozen policy unchanged during evaluation.

## Metrics

- nDCG@10
- Recall@100
- Recall@1000
- Dense invocation rate
- Dense invocation reduction
- Paired bootstrap confidence interval
- Difference against fallback-aware random routing
- Difference against BGE alone

## Success criteria

The point estimate should meet the original reduction
and effectiveness targets.

Statistical non-inferiority requires the lower paired
95% bootstrap bound to exceed -0.02.

Routing usefulness requires evidence beyond simply
matching random allocation.

## Limitations

Dense-call counts are not measured latency.

Hashing resolves ties but does not predict relevance.

A single independent corpus cannot establish universal
generalization.

The cutoff may yield a different invocation rate on
SciFact because query distributions differ.

## Results

Pending independent evaluation.

## SciFact baseline generation (004B)

Generate the independent corpus and retrieval rankings using:

    conda activate pyserini
    caffeinate -i bash scripts/prepare_scifact.sh

The script verifies the official BEIR archive checksum,
preserves the frozen NFCorpus routing policy, and records
input hashes and research code revisions.

Retrieval configurations:

- BM25 with stored Lucene document vectors.
- BGE-base-en-v1.5 with mean pooling and L2 normalization.
- CPU inference with batch size 32.
- Retrieval depth of 1000.
- No relevance-based tuning on SciFact.

Generated artifacts remain under:

    results/experiment-004/scifact-baselines/

This stage generates baseline rankings only.
Independent effectiveness evaluation follows in 004C.

## Baseline generation results (004B)

Completed on 2026-12-19.

- Corpus documents: 5,183
- Total queries: 1,109
- BM25 indexing errors: 0
- BGE encoding batches: 162/162
- BM25 retrieval rows: 1,088,902
- BGE retrieval rows: 1,109,000
- Dataset archive checksum: passed
- Research revision: 8554ea4

## Frozen-policy evaluation (004C)

Apply the frozen coverage policy to all SciFact queries
before opening test relevance judgments.

The evaluation implementation:

- Verifies the frozen policy against its original Git commit.
- Verifies the recorded baseline artifact checksums.
- Extracts lexical coverage from stored Lucene document vectors.
- Persists routing decisions before reading test judgments.
- Evaluates the 300 SciFact test queries.
- Compares BM25, BGE, always-on RRF and adaptive RRF.
- Computes fallback-aware random and matched-budget oracle references.
- Computes paired bootstrap intervals using 2,000 resamples.
- Uses 5,000 random allocations at the realized retrieval budget.

Run from the repository root:

    conda activate pyserini
    export PYSERINI_ROOT="$HOME/Desktop/Development/Work/masters/pyserini"
    python experiments/evaluate_scifact.py --self-test
    python experiments/evaluate_scifact.py --pyserini-root "$PYSERINI_ROOT"

The NFCorpus-calibrated policy must remain unchanged.
No SciFact relevance-based threshold tuning is permitted.

Dense invocation counts represent simulated retrieval usage,
not measured end-to-end latency.

Results: completed; see the findings below.

## Independent evaluation results

Completed on 2026-12-19.

Research revision: fc0903f3e1019e2288b0fb93af3af4cd5c6f0d06

The frozen policy was evaluated on 300 SciFact test
queries without relevance-based recalibration.

| Method | nDCG@10 | R@100 | R@1000 | Dense calls |
|---|---:|---:|---:|---:|
| BM25 | 0.6789 | 0.9253 | 0.9767 | 0 |
| BGE | 0.7484 | 0.9700 | 0.9933 | 300 |
| Always-on RRF | 0.7367 | 0.9800 | 0.9933 | 300 |
| Adaptive | 0.7373 | 0.9800 | 0.9933 | 290 |
| Matched random (expected) | 0.734732 | - | - | 290 |
| Matched-budget oracle | 0.755767 | - | - | 290 |

### Statistical analysis

- Dense invocation reduction: 3.33%.
- Adaptive minus RRF nDCG@10: +0.000650.
- Paired 95% bootstrap interval: [-0.001673, 0.003691].
- Adaptive minus BGE nDCG@10: -0.011140.
- Paired 95% bootstrap interval against BGE:
  [-0.034335, 0.011416].
- Improvement over expected matched random: +0.002575.
- Random allocations matching or exceeding adaptive: 11.1%.

The non-inferiority criterion against RRF was met.
However, the combined effectiveness and dense invocation
reduction target was not achieved.

### Cross-collection coverage distribution

NFCorpus development contained 154 completely covered
queries among 291 eligible queries (52.92%).

SciFact test contained 16 completely covered queries
among 300 eligible queries (5.33%).

Because the frozen coverage threshold was 1.0, incomplete
coverage always triggered dense retrieval. At most 5.33%
of SciFact queries could avoid dense retrieval under
this rule, regardless of the hash tie-breaking cutoff.

The results demonstrate that the fixed policy did not
transfer its intended invocation budget across collections.

Differences in query formulation are a possible explanation,
but their contribution requires further analysis.

### Conclusion

The frozen lexical coverage policy maintained ranking
effectiveness relative to RRF but did not achieve the
predefined computational reduction target on SciFact.

The evidence does not establish superiority over random
routing or BGE alone. No latency reduction was measured.

### Reference results

- [Summary](../../reference-results/004/summary.csv)
- [Evaluation report](../../reference-results/004/report.json)
- [Frozen policy](../../configs/coverage-policy-v1.json)
