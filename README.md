# Query-Adaptive Hybrid Retrieval

**Exploratory reproducible information retrieval study | Samuel Kayode (@samkaypro)**

Can a lightweight routing policy decide when to invoke dense retrieval after BM25, retaining ranking effectiveness while reducing dense retrieval calls? This repository investigates that question using NFCorpus, BM25, BGE-base-en-v1.5 and reciprocal rank fusion (RRF). It is an independent research project inspired by the Castorini Foundations of Retrieval exercises; it is not an official Castorini project, a supervised Waterloo project, or a peer-reviewed paper.

## Problem statement

Always-on hybrid retrieval executes both sparse and dense retrieval for every query. Some queries may be adequately served by BM25, while others benefit from semantic retrieval. Predicting that benefit without first executing the dense retriever is the central challenge.

## Aim and objectives

Evaluate simple, interpretable signals available after sparse retrieval to decide whether to invoke dense retrieval. Reproduce sparse and dense baselines; construct an RRF baseline; evaluate score-gap, query features and IDF-weighted coverage against fallback-aware random and oracle routing under matched budgets; quantify effectiveness loss and uncertainty; subsequently validate generalization and measure live runtime.

Initial exploratory target: at least 25% fewer dense calls with at most 0.02 absolute nDCG@10 loss relative to always-on RRF. This is a target, not a demonstrated guarantee. The original test set has already been examined; later method selection uses development data only.

## Start here

- [Research report (working manuscript)](docs/research-report.md)

- [Environment and baseline reproduction](docs/setup.md)
- [001 — Normalized BM25 score-gap routing](docs/experiments/001-score-gap.md)
- [002 — Lightweight feature-based routing](docs/experiments/002-feature-routing.md)
- [003 — IDF-weighted query term coverage](docs/experiments/003-lexical-coverage.md)
- [004 — Independent SciFact validation](docs/experiments/004-independent-validation.md)
- [004D — Cross-collection failure analysis](docs/experiments/004d-coverage-shift.md)
- [Research protocol and next experiment](docs/research-plan.md)
- [References](docs/references.md)
- [Reproduction log](docs/reproduction-log.md)
- [Recorded result snapshots](reference-results/README.md)

## Results so far

### Experiment 001: NFCorpus test (323 queries)

| Method | nDCG@10 | R@100 | R@1000 | Dense calls |
|---|---:|---:|---:|---:|
| BM25 | 0.3218 | 0.2457 | 0.3704 | 0 |
| BGE | 0.3808 | 0.3441 | 0.6669 | 323 |
| Always-on RRF | 0.3718 | 0.3431 | 0.6615 | 323 |
| Score-gap routing | 0.3563 | 0.3065 | 0.5655 | 219 |
| Fallback-aware random (expected) | 0.357489 | — | — | 219 |

Score-gap routing avoided 104 dense calls (32.20%), but did not outperform the fallback-aware random reference. Its paired 95% bootstrap interval relative to full RRF was [-0.02287, -0.00838], so the predefined non-inferiority criterion was not met. BGE alone also outperformed RRF.

### Experiments 002–003: development-only grouped folds (323 queries)

| Method | nDCG@10 | Dense calls |
|---|---:|---:|
| Always-on RRF | 0.346882 | 323 |
| Fallback-aware random (expected) | 0.333521 | 240 |
| Low score gap | 0.332112 | 240 |
| Three-feature ridge | 0.334973 | 240 |
| Low IDF coverage | 0.336750 | 240 |
| Ridge + coverage | 0.336688 | 240 |
| Matched-budget hindsight oracle | 0.361114 | 240 |

IDF coverage is the strongest observed lightweight priority signal in this development probe, but the improvement is small and falls within the central 95% random-allocation range. These are exploratory, not independent confirmation or proof of statistical superiority. The fixed per-fold quotas are offline batch allocations; dense-call counts are not measured latency.

### Experiment 004: Independent SciFact test

| Method | nDCG@10 | R@100 | R@1000 | Dense calls |
|---|---:|---:|---:|---:|
| BM25 | 0.6789 | 0.9253 | 0.9767 | 0 |
| BGE | 0.7484 | 0.9700 | 0.9933 | 300 |
| Always-on RRF | 0.7367 | 0.9800 | 0.9933 | 300 |
| Adaptive | 0.7373 | 0.9800 | 0.9933 | 290 |

The frozen coverage policy maintained effectiveness
relative to RRF but avoided only 3.33% of dense calls,
missing the predefined 25% reduction target.

Complete lexical coverage occurred in 52.92% of eligible
NFCorpus development queries but only 5.33% of SciFact
test queries. The frozen routing threshold therefore
failed to transfer its intended invocation budget.

See [Experiment 004](docs/experiments/004-independent-validation.md).

### Experiment 004D: Coverage distribution shift

| Metric | NFCorpus development | SciFact test |
|---|---:|---:|
| Mean query length | 3.38 | 12.51 |
| Median query length | 2 | 12 |
| Mean lexical coverage | 0.7994 | 0.6589 |
| Complete coverage rate | 52.92% | 5.33% |
| Spearman: length vs coverage | -0.7435 | -0.1754 |
| Spearman: coverage vs RRF gain | -0.1266 | -0.2222 |

The post-hoc analysis identifies a substantial difference
in lexical coverage distributions across collections.

The fixed threshold did not transfer its intended
dense invocation budget. Query length may contribute
to this difference, but the analysis does not establish
a causal explanation.

![Coverage distribution](reference-results/004/diagnostics/coverage_distribution.png)

![Budget transfer](reference-results/004/diagnostics/budget_transfer.png)

See the [complete diagnostic analysis](reference-results/004/diagnostics/README.md).

## Reproduce

With the existing pinned Pyserini environment and local NFCorpus artifacts prepared as described in [Setup](docs/setup.md):

```bash
conda activate pyserini
export PYSERINI_ROOT=/absolute/path/to/pyserini
python experiments/experiment.py --self-test
python experiments/lexical_coverage_probe.py --self-test
bash scripts/run.sh "$PYSERINI_ROOT" results/reproduction-001
python scripts/diagnose_fallback.py results/reproduction-001 --output results/reproduction-001/fallback-aware.json
python experiments/dev_routing_probe.py results/reproduction-001/dev_per_query.csv --output results/reproduction-002/dev_routing_probe.json
python experiments/lexical_coverage_probe.py results/reproduction-001/dev_per_query.csv --pyserini-root "$PYSERINI_ROOT" --output results/reproduction-003/lexical_coverage.json
```

Use fresh output paths; never overwrite previous experimental evidence. The scripts intentionally depend on the pinned NFCorpus artifacts. They are not yet generalized to other datasets.

## Repository contents

```text
adaptive-hybrid-retrieval/
├── README.md
├── CITATION.cff
├── .gitignore
├── experiments/
│   ├── experiment.py
│   ├── dev_routing_probe.py
│   └── lexical_coverage_probe.py
├── scripts/
│   ├── run.sh
│   └── diagnose_fallback.py
├── docs/
│   ├── setup.md
│   ├── protocol-001.md
│   ├── research-plan.md
│   ├── references.md
│   ├── reproduction-log.md
│   ├── experiment-template.md
│   └── experiments/
│       ├── 001-score-gap.md
│       ├── 002-feature-routing.md
│       └── 003-lexical-coverage.md
├── reference-results/
│   ├── 001/
│   ├── 002/
│   └── 003/
└── results/  # Generated locally; ignored by Git
```

Run the reproduction commands from the repository root.

## Research status

Experiments 001-004 have been completed. Independent
SciFact validation maintained effectiveness but did not
meet the dense invocation reduction target.

The cross-collection failure analysis has been completed.
The next step is consolidation into an academic research report.

Live latency measurements, clean-machine reproduction,
and peer review remain outstanding.

Implementation and documentation were developed with AI assistance; the author is responsible for reviewing the code, reproducing experiments and interpreting the findings. See the upstream [Pyserini](https://github.com/castorini/pyserini) and [Anserini](https://github.com/castorini/anserini) projects and the [literature](docs/references.md) for their original work. Do not redistribute datasets or model weights without checking their terms. This repository does not grant a license to third-party assets.
