# Research plan and decision log

## Current question

Can a post-BM25 policy identify which queries warrant additional dense retrieval at a competitive effectiveness/resource trade-off? The initial 25% call reduction and 0.02 loss margin remain unchanged. This is related to existing query-dependent retrieval strategy selection work, not a claim of novelty.

## Completed

- 001: original development-fitted score-gap threshold, test evaluation and fallback-aware diagnostic. Point targets met; non-inferiority and discretionary routing advantage not established.
- 002: development-only grouped feature probe. Ridge slightly exceeds expected matched random, inconclusive.
- 003: development-only coverage ablation. Low coverage priority and augmented ridge offer small improvements; no independent confirmation.

## Proposed next step (not run)

Freeze a simple coverage-based policy before opening relevance labels for a new evaluation corpus. Prefer a simple policy for interpretability rather than further feature tuning on the same development queries. Define a deterministic, label-independent tie rule; examine sensitivity to the 154 fully covered queries using development data only. Decide how a threshold learned on development data will transfer to individual queries (fixed per-fold quotas are not a deployable policy). Record the frozen threshold, preprocessing, code revision and target before new evaluation. A candidate independent BEIR corpus is SciFact; first verify availability, compatible splits and that the evaluation labels have not already been used in this project. Do not assume the existing NFCorpus-specific scripts generalize automatically.

Evaluate BM25, BGE, full RRF, fallback-aware random at the realized call count, frozen coverage policy and an oracle diagnostic. Report paired effectiveness differences, uncertainty, recall and realized call rates. Interpret results against both full RRF and BGE alone. In a separate live experiment, measure end-to-end latency including BM25, term-vector extraction, dense encoding/search and fusion using controlled warm/cold conditions. Offline call savings alone are not latency savings.

## Reproducibility practice

Before a new experiment: write the question, hypothesis, data split, decision rule, baselines, success criteria and limitations; commit that protocol. Run to a fresh local output directory. After execution, record the exact invocation, environment, code commit, input hashes and metrics, including negative findings. Commit the small result summaries and a dated reproduction log. Preserve previous snapshots rather than overwriting them. Only claim a result after inspecting the actual output.

## Publication and attribution

Independent exploratory work; no supervisor approval, affiliation or paper acceptance is implied. Code and docs were developed with AI assistance. Review licensing and provenance before making the repository public; keep raw benchmark assets local until redistribution terms are verified.

## Experiment 004 decision: 2026-12-19

Independent SciFact validation is complete.

The frozen lexical coverage policy achieved a 3.33%
dense invocation reduction, below the 25% target.

Ranking effectiveness relative to RRF was maintained,
but predictable cross-collection budget transfer was
not established.

SciFact is now an inspected evaluation collection.
Any subsequent parameter tuning on SciFact must be
reported as exploratory rather than independent validation.

The next investigation will characterize coverage
distribution differences and routing failure cases
without modifying the frozen policy.

A full live latency benchmark is deferred until its
research value is established.
