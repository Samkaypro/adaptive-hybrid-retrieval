# Experiment 004D: Cross-collection failure analysis

## Research question

Why did the frozen NFCorpus-calibrated lexical coverage
policy fail to transfer its invocation budget to SciFact?

## Methodology

Post-hoc descriptive analysis of existing experimental
results. No new retrieval runs or policy modifications.

Compare:

- Query length distributions.
- IDF-weighted lexical coverage distributions.
- Coverage and query length correlations.
- Coverage and hybrid retrieval gain correlations.
- Per-query BM25 and RRF effectiveness.
- Effectiveness of the ten skipped SciFact queries.

This analysis follows inspection of Experiment 004C
and must not be interpreted as independent confirmation.

## Reproduction

    conda activate pyserini
    python experiments/analyze_coverage_shift.py

The script verifies the input hashes and automatically
generates statistical summaries, figures and documentation.

## Results

See the generated analysis after execution.

## Recorded findings

- [Full analysis and figures](../../reference-results/004/diagnostics/README.md)
- [Statistical results](../../reference-results/004/diagnostics/analysis.json)
- [Skipped query analysis](../../reference-results/004/diagnostics/skipped_queries.csv)
