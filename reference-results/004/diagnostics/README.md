# Experiment 004D: Cross-collection failure analysis

Post-hoc descriptive analysis; no policy changes.

Research revision: `0e66b743ee00be71c056d510b1c6b067f1c42c54`.

## Results

| Measure | NFCorpus development | SciFact test |
|---|---:|---:|
| Queries | 323 | 300 |
| Eligible queries | 291 | 300 |
| Complete coverage count | 154 | 16 |
| RRF wins vs BM25 | 156 | 87 |
| BM25 wins vs RRF | 48 | 19 |
| Ties | 119 | 194 |
| Complete coverage (%) | 52.920962 | 5.333333 |
| Mean coverage | 0.799409 | 0.658876 |
| Median query words | 2.000000 | 12.000000 |
| Spearman: length vs coverage | -0.743527 | -0.175439 |
| Spearman: coverage vs RRF gain | -0.126595 | -0.222236 |

## Interpretation

Complete lexical coverage was far less common on SciFact. At the frozen cutoff of 1.0, only completely covered queries could avoid a dense invocation. Thus the maximum possible reduction with that cutoff was 16/300 (5.33%), irrespective of the hash cutoff.

Of the ten skipped SciFact queries, BM25 beat RRF on one, lost on one, and tied on eight. Their aggregate contribution was +0.000650 nDCG@10 relative to full RRF. This is descriptive, not evidence that skipping is universally safe.

## Figures

![budget transfer](budget_transfer.png)

![complete coverage](complete_coverage.png)

![coverage distribution](coverage_distribution.png)

![length coverage](length_coverage.png)

![query lengths](query_lengths.png)

![skipped queries](skipped_queries.png)

## Limitations

- NFCorpus development versus SciFact test; dataset and split differences confounded.
- Rounded per-query trec_eval values; descriptive correlations, not causal evidence.
- No latency measurement or retuning.

See [analysis.json](analysis.json) and [skipped_queries.csv](skipped_queries.csv) for the full descriptive statistics.
