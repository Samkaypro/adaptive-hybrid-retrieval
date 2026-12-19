# Experiment 004: Independent validation

Status: Proposed; independent evaluation not yet executed.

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

Results: pending execution.
