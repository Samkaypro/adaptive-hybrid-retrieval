# Experiment 001: Normalized BM25 score-gap routing

_Date run: 2026-12-19 | Scope: NFCorpus development and test; offline replay_

## Objective

Test whether BM25 score separation predicts which queries benefit from BM25+BGE fusion. The original target was at least 25% fewer dense calls with at most 0.02 absolute test nDCG@10 loss versus full RRF.

## Method

RRF uses k=60, the first 1,000 available documents per input, and truncates the fused ranking to 1,000. Ties in fused scores are broken by ascending document ID. Unique rank-surrogate scores preserve this order in trec_eval. BM25 and BGE baseline scores are kept for evaluation.

Compute `gap = max(0, (s1-s2)/max(abs(s1), 1e-12))`, or zero if fewer than two BM25 results. Invoke BGE and fuse when `gap <= threshold`; otherwise retain BM25. Enumerate thresholds on 324 development queries and maximize mean nDCG@10 subject to at most 75% dense calls. Break effectiveness ties toward fewer calls. Freeze the threshold before testing 323 queries. See [original protocol](../protocol-001.md).

## Run

```bash
bash scripts/run.sh "$PYSERINI_ROOT" results/reproduction-001
python scripts/diagnose_fallback.py results/reproduction-001 --output results/reproduction-001/fallback-aware.json
```

## Results

| Split | System | nDCG@10 | R@100 | R@1000 | Dense calls |
|---|---|---:|---:|---:|---:|
| Dev | BM25 | 0.2886 | 0.2262 | 0.3348 | 0 |
| Dev | BGE | 0.3508 | 0.3510 | 0.6987 | 324 |
| Dev | RRF | 0.3485 | 0.3448 | 0.6880 | 324 |
| Dev | Adaptive | 0.3344 | 0.3208 | 0.6106 | 237 |
| Test | BM25 | 0.3218 | 0.2457 | 0.3704 | 0 |
| Test | BGE | 0.3808 | 0.3441 | 0.6669 | 323 |
| Test | RRF | 0.3718 | 0.3431 | 0.6615 | 323 |
| Test | Adaptive | 0.3563 | 0.3065 | 0.5655 | 219 |

Frozen threshold: 0.1123247264021888. On test, 104 calls avoided (32.20%). The observed loss of 0.0155 satisfies the point-estimate target, but the paired 95% bootstrap interval [-0.022867, -0.008377] crosses the -0.02 margin. Non-inferiority is not established. The oracle using test labels reaches 0.381593 at the same budget; it is a hindsight bound, not a usable system.

## Diagnostic follow-up: match the fallback

| Quantity | Dev | Test |
|---|---:|---:|
| Mandatory calls (<2 sparse hits) | 32 | 28 |
| Discretionary calls | 205 | 191 |
| Adaptive nDCG@10 | 0.334368 | 0.356252 |
| Fallback-aware random (expected) | 0.334411 | 0.357489 |
| Adaptive minus random | -0.000043 | -0.001237 |
| Random draws at least as good | 51.29% | 68.19% |

The initial unconstrained random comparison (0.355685 on test) favored the router slightly, but allowed random allocation to skip empty/one-hit cases. Matching fallback reverses that advantage. Among test queries, 45 favor BM25 over RRF, 142 favor RRF and 136 tie at reported precision. One normalized query text overlaps the development and test splits; removing it gives test adaptive 0.355820 versus RRF 0.371400. This is a post-hoc sensitivity check, not a new test.

## Interpretation and limitations

The score gap has not demonstrated useful discretionary routing beyond matched fallback. BGE alone is a stronger aggregate ranking baseline than RRF. The observed call reduction does not establish runtime savings; recall falls and confidence bounds do not meet the original non-inferiority criterion. The test set is no longer untouched. This motivates development-only probes 002 and 003, not changing the initial success margin.

## Artifacts

[Summary](../../reference-results/001/summary.csv) · [Frozen policy](../../reference-results/001/frozen_policy.json) · [Original report](../../reference-results/001/report.json) · [Fallback diagnostic](../../reference-results/001/fallback-aware.json)
