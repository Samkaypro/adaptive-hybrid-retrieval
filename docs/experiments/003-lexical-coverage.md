# Experiment 003: IDF-weighted query term coverage

_Date run: 2026-12-19 | Scope: development-only exploratory probe_

## Objective

Evaluate whether the highest-ranked BM25 document's lexical coverage of informative query terms provides a better routing signal than simple score and query features.

## Method

Use the pinned Lucene index's analyzer, term statistics and stored document vectors. For unique analyzed query terms T and the top-ranked document's analyzed terms D, define:

```text
idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
coverage(T, D) = sum(idf(t) for t in T intersect D) / sum(idf(t) for t in T)
```

Use df=0 for unseen terms. Do not stem the indexed terms twice. For fewer than two BM25 hits, use mandatory fallback rather than compute coverage. A missing document vector or empty analyzed query for an eligible row is an error. A coverage of 1 means lexical presence, not relevance. Rank eligible queries by ascending coverage, with query-ID tie breaking; also add coverage to the existing ridge model and repeat the exact 002 folds, budget, seed and regularization. Check run alignment and verify 002's ridge reference before interpreting changes.

## Run

```bash
python experiments/lexical_coverage_probe.py --self-test
python experiments/lexical_coverage_probe.py results/reproduction-001/dev_per_query.csv \
  --pyserini-root "$PYSERINI_ROOT" \
  --output results/reproduction-003/lexical_coverage.json
```

## Results

| Strategy | nDCG@10 | Delta vs matched random | Fraction of random draws >= method |
|---|---:|---:|---:|
| Low gap | 0.332112 | -0.001409 | 68.10% |
| Low hit count | 0.330016 | -0.003505 | 87.26% |
| Longer query | 0.333819 | +0.000298 | 45.92% |
| Original ridge | 0.334973 | +0.001452 | 32.54% |
| Low IDF coverage | 0.336750 | +0.003229 | 15.02% |
| Ridge + coverage | 0.336688 | +0.003167 | 15.52% |

Random expected nDCG@10: 0.333521; central 95% allocation range [0.327718, 0.339318]. Same 240 dense calls, including 32 fallback calls. Adding coverage improves the original ridge by 0.001715; the simple coverage priority narrowly exceeds augmented ridge by 0.000062. This difference does not establish superiority. The gain is inside the random allocation range. No original test labels were accessed by 003.

### Coverage observations

3,633 indexed documents; 22,111 indexed terms; 271 distinct top-document vectors read. Among 291 eligible queries, mean coverage is 0.799409; min 0.148008; max 1.0. Of these, 154 (52.92%) have full coverage, leaving a large tie group. Query-ID tie breaking may therefore affect allocations and deserves a sensitivity check before a frozen online rule is selected. The fold results show varying effectiveness; the new feature is not uniformly superior.

## Interpretation

Coverage is a useful candidate for further study but not a proven improvement. Stop exploratory feature accumulation on NFCorpus. The next phase should pre-specify a transferable threshold/tie rule and evaluation on a fresh corpus. Retain BGE alone, full RRF, and fallback-aware random as comparisons. Measure extraction overhead as part of actual end-to-end cost.

## Artifacts

[Full result, including input hashes and per-fold metrics](../../reference-results/003/lexical_coverage.json). The generated `lexical_features.csv` is retained locally, not distributed in the reference snapshot.
