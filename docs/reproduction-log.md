# Reproduction log

These are author-reported local runs, not independent third-party reproductions. All used Pyserini [`3e71c1d`](https://github.com/castorini/pyserini/commit/3e71c1dbfd3f85238508d01ffd340c4586600def) and Anserini backend [`5aca3c2`](https://github.com/castorini/anserini/commit/5aca3c20074f0b8c09e07fa4e802dabc104011f5). No research-repository commit ID existed when these runs were made; do not attribute them retroactively to a commit that did not exist.

| Date | Author | Experiment | Outcome | Local result path |
|---|---|---|---|---|
| 2026-12-19 | [@samkaypro](https://github.com/samkaypro) | [001](experiments/001-score-gap.md) | Completed; baseline match; non-inferiority not established | `results/20261219-131606/` |
| 2026-12-19 | [@samkaypro](https://github.com/samkaypro) | [001 diagnostic](experiments/001-score-gap.md#diagnostic-follow-up-match-the-fallback) | Completed; fallback-aware random exceeds adaptive | Original per-query CSVs |
| 2026-12-19 | [@samkaypro](https://github.com/samkaypro) | [002](experiments/002-feature-routing.md) | Completed; grouped development results reproduced locally | `results/experiment-002/` |
| 2026-12-19 | [@samkaypro](https://github.com/samkaypro) | [003](experiments/003-lexical-coverage.md) | Completed; original ridge check passed; lexical coverage inconclusive | `results/experiment-003/` |
| 2026-12-19 | [@samkaypro](https://github.com/samkaypro) | [004](experiments/004-independent-validation.md) | Completed; effectiveness retained; reduction target not met | `results/experiment-004/scifact-evaluation/` |
| 2026-12-19 | [@samkaypro](https://github.com/samkaypro) | [004D](experiments/004d-coverage-shift.md) | Completed; [0e66b74](https://github.com/Samkaypro/adaptive-hybrid-retrieval/commit/0e66b743ee00be71c056d510b1c6b067f1c42c54) | `results/experiment-004/coverage-shift-complete/` |

## Future entry format

Add entries in chronological order after a run is verified. Include date, author, experiment, research code commit (seven-character link text with full hash in URL), upstream revisions, output/manifest path, and any discrepancy. Log the research code revision *before* execution, not the later results commit. Keep failures as well as successes. Record machine and environment changes in the relevant experiment page. Do not add an entry for an unexecuted experiment.
