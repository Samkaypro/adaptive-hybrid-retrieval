# Experiment 002: Lightweight feature-based routing

_Date run: 2026-12-19 | Scope: development-only exploratory probe_

## Objective

Investigate whether three cheap signals available after BM25 jointly predict the benefit of hybrid retrieval better than the score-gap heuristic. The target is `nDCG@10(RRF) - nDCG@10(BM25)` for a query.

## Method

Features: log(1 + BM25 hit count), normalized score gap and log(1 + whitespace-token query length). Standardize using eligible training rows only, then fit ridge regression (alpha=10) to predict gain. Use five folds grouped by normalized query text, seed 20261219; exclude the one known cross-split overlapping text, leaving 323 queries / 322 groups. Allocate floor(0.75 * fold size) dense calls per held-out fold, with mandatory fallback for queries with fewer than two BM25 hits. Prioritize predicted gain for the remaining calls; break score ties by query ID. Compare all methods at identical per-fold quotas, with 5,000 random allocations and an oracle selecting true gains. This is not an online threshold policy.

## Run

```bash
python experiments/dev_routing_probe.py results/reproduction-001/dev_per_query.csv \
  --output results/reproduction-002/dev_routing_probe.json
```

## Results

| Strategy | nDCG@10 | Delta vs matched random |
|---|---:|---:|
| Low hit count | 0.330016 | -0.003505 |
| Low gap | 0.332112 | -0.001409 |
| Random (expected) | 0.333521 | 0 |
| Longer queries | 0.333819 | +0.000298 |
| Ridge | 0.334973 | +0.001452 |
| Oracle | 0.361114 | +0.027593 |

Every selective strategy invokes dense retrieval for 240/323 queries (25.70% avoided), including 32 mandatory calls. Full RRF scores 0.346882 and BGE 0.349235. The central random allocation range is [0.327718, 0.339318]; 32.54% of draws equal or exceed ridge. The small development improvement is not convincing evidence of predictive ability. These folds use development data already analyzed in 001.

## Artifacts

[Full result including fold-level metrics](../../reference-results/002/dev_routing_probe.json). Local reproduction on the author's MacBook matched the earlier development run. See [003](003-lexical-coverage.md) for the one-feature ablation.
