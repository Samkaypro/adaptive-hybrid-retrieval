# On the Cross-Collection Generalization of Query-Adaptive Hybrid Retrieval

## An empirical study of lexical coverage and dense invocation budgets

**Samuel Kayode (@samkaypro)** · Independent research report · 19 December 2026  
**Status:** Working manuscript for author review; not peer reviewed.  
**Experimental record:** [GitHub snapshot b5abbca](https://github.com/Samkaypro/adaptive-hybrid-retrieval/tree/b5abbcadee6d6828cbb50b2dd09e709866ccf582)

## Abstract

Hybrid retrieval combines lexical and dense rankings but may invoke a neural retriever even when sparse retrieval is adequate. We investigate whether inexpensive post-BM25 signals can identify queries that warrant an additional dense retrieval invocation. Using Pyserini, BM25, BGE-base-en-v1.5 and reciprocal rank fusion (RRF), we evaluate score-gap routing, lightweight regression and IDF-weighted top-document query coverage on NFCorpus, then transfer a frozen coverage-based policy to SciFact. The score-gap pilot avoided 32.20% of dense invocations on NFCorpus test, but did not outperform a fallback-aware random reference and did not establish non-inferiority within the chosen 0.02 nDCG@10 loss margin. On NFCorpus development data, coverage-based routing produced a small, inconclusive advantage over matched random allocation. Independent SciFact evaluation yielded 0.7373 nDCG@10 versus 0.7367 for full RRF, but avoided only 3.33% of dense invocations, below the 25% target. Complete lexical coverage occurred in 52.92% of eligible NFCorpus development queries and 5.33% of SciFact test queries. This difference explains why the frozen cutoff could not retain its intended invocation budget. The study illustrates the limitations of transferring a fixed lexical routing threshold between collections and the importance of evaluating matched-budget references and realized invocation rates. All invocation savings are offline estimates; runtime and energy savings were not measured.

**Keywords:** information retrieval; hybrid retrieval; query-adaptive routing; query performance prediction; lexical coverage; cross-collection evaluation; reproducibility.

## 1. Introduction

Sparse retrieval and neural dense retrieval offer different matching mechanisms. Applying both and fusing their rankings can improve retrieval on some queries, but always-on fusion requires both retrieval stages even when one ranking is sufficient. The question is not whether dense retrieval can improve an individual query in hindsight, but whether its incremental benefit can be predicted using information available before it is invoked.

We investigate a sparse-first architecture in which BM25 is executed for every query, and a decision rule chooses between returning BM25 results or invoking BGE and combining the two rankings. We retain dense-only BGE as a separate baseline, because the full hybrid is not necessarily the strongest system. Our exploratory target is at least 25% fewer dense invocations relative to always-on RRF while allowing no more than 0.02 absolute nDCG@10 loss. This target is a study design choice, not an externally established tolerance.

The investigation asks three questions. First, do simple post-retrieval signals outperform random allocation once mandatory fallback cases are controlled? Second, does a policy calibrated on one collection preserve its effectiveness and invocation budget on another? Third, what properties of the observed query populations help explain a failure to transfer? The contribution is an empirical, reproducible investigation of these questions, not a claim to have invented adaptive hybrid retrieval or to have achieved state-of-the-art effectiveness.

## 2. Related work and positioning

Arabzadeh, Yan and Clarke [1] investigated per-query selection among sparse, dense and hybrid retrieval on MS MARCO with a classifier, explicitly connecting selection to resource and latency trade-offs. Our study shares the selective retrieval objective but restricts the decision space to BM25 or BM25-plus-BGE after sparse retrieval. It emphasizes lightweight post-BM25 features, a fallback-matched random reference and transfer of a frozen invocation policy. It is not a reproduction or direct effectiveness comparison with their classifier.

Query performance prediction (QPP) is closely related. Chifu et al. [2] analyze the generalization of QPP across retrieval models and collections and report limited gains in selective processing. Our experiments focus on predicting the *incremental* effectiveness of full RRF over BM25 rather than absolute BM25 effectiveness. The observed weakness of routing signals and collection dependence are consistent with the broader limitations identified by that work. Recent query-adaptive fusion research, such as Posokhov et al. [3], varies sparse/dense mixing weights by query; our binary invocation decision addresses a different question, since altering fusion weights alone does not necessarily avoid an encoder call.

BEIR [4] provides heterogeneous retrieval evaluation, including NFCorpus [5] and SciFact [6]. The reproducible reference implementations and cross-dataset analysis of Kamalloo et al. [7], and the Pyserini toolkit [8], motivate the version-pinned experimental record used here. RRF [9] supplies a simple rank-based fusion reference. Its empirical success in earlier evaluations does not guarantee that it improves every dense baseline or every collection.

These are selected, directly relevant precedents, not a systematic literature review. No priority or novelty claim is made for the coverage measure, the routing architecture or the general existence of distribution shift.

## 3. Experimental design

### 3.1 Collections and data use

| Collection | Documents | Total available queries | Evaluated population |
|---|---:|---:|---|
| NFCorpus | 3,633 | 3,237 | 324 development and 323 test queries in Experiment 001 |
| NFCorpus | 3,633 | 3,237 | 323 development queries after excluding one known normalized cross-split duplicate in Experiments 002–004A |
| SciFact | 5,183 | 1,109 | 300 test queries in Experiment 004C |

NFCorpus was used for exploration and calibration. The original NFCorpus test baseline aggregates had already been inspected, and Experiment 001 also evaluated the test split. Subsequent exploratory feature selection used development data only; the known normalized query-text overlap was excluded in Experiments 002–004A. SciFact was used for independent routing-policy validation within this project. The transfer policy was frozen before the new evaluation; this does not establish absence of overlap with neural model pretraining data. The SciFact test set became inspected after Experiment 004C and is not an untouched test set for future tuning.

### 3.2 Retrievers and fusion

BM25 rankings were generated with Lucene through Pyserini, including stored document term vectors. Dense retrieval used BAAI/bge-base-en-v1.5 with mean pooling and L2 normalization and a Faiss index. Both candidate lists were truncated to depth 1,000. The reciprocal rank fusion score for document d is:

$$RRF(d)=\sum_{r\in\{BM25,BGE\},\,d\in r}\frac{1}{60+\operatorname{rank}_r(d)}.$$

Fused results were sorted by decreasing score and ascending document ID for ties, truncated to 1,000, and written using unique monotone surrogate scores to preserve the fused ordering in evaluation. The original component runs retain their scores. This specific configuration is not asserted to reproduce any official BEIR leaderboard baseline.

### 3.3 Routing features and policy

Experiment 001 uses the normalized top-two BM25 score gap:

$$G(q)=\frac{s_1-s_2}{\max(|s_1|,10^{-12})}.$$

Queries with fewer than two sparse results receive a gap of zero. A development sweep chooses the threshold maximizing development nDCG@10 subject to the invocation budget. The selected threshold was approximately 0.112325. The subsequent fallback-aware diagnostic treats all fewer-than-two-hit queries as mandatory dense invocations in both the evaluated policy and random reference.

Experiment 002 uses the score gap, log-transformed BM25 hit count and log-transformed whitespace query length to predict the nDCG@10 gain from RRF over BM25. Ridge regression (alpha 10) is fitted with training-fold standardization. Five grouped development folds keep identical normalized query texts together; every method receives the same floor-of-75%-per-fold budget and mandatory fallback. The fixed fold quotas measure offline allocation, not deployable independent query decisions.

Experiment 003 adds IDF-weighted query coverage by the top BM25 document. Let T(q) be the set of distinct analyzed query terms, V(d1) the top document's stored term vector vocabulary, N the collection document count and df(t) the document frequency of term t. Define

$$w(t)=\log\left(1+\frac{N-df(t)+0.5}{df(t)+0.5}\right),\qquad C(q)=\frac{\sum_{t\in T(q)\cap V(d_1)}w(t)}{\sum_{t\in T(q)}w(t)}.$$

Terms absent from the collection receive df=0 and remain in the denominator. This measure captures lexical presence, not semantic equivalence or relevance. The same grouped folds and budget are used to compare low-coverage priority alone with an augmented ridge model.

Experiment 004A converts coverage priority into a frozen per-query decision. It calibrates using NFCorpus development features without relevance scores, forces fallback when fewer than two BM25 results exist, rounds coverage to 12 decimal places, and orders equal-coverage queries by the SHA-256 digest of the normalized query text prefixed with seed 20261219 and a colon. Normalization case-folds and collapses whitespace. The selected cutoff is the last feasible key under the global 75% development budget. The actual cutoff is coverage 1.0 and hash `73e0c3dd0dbb5f72d93a02a33f7bd86afaf0b0b4178d4adf2ed3883827fa4d7c`. Dense retrieval is invoked for mandatory fallback or when the coverage/hash pair is no greater than this cutoff. The hash resolves ties deterministically; it is not a relevance predictor. The frozen policy is distinct from the grouped allocation in Experiments 002–003 and is not assumed to have the same effectiveness.

### 3.4 Evaluation

We report nDCG@10, recall@100 and recall@1000 using the Anserini-bundled trec_eval implementation. For each adaptive policy, we report the realized invocation count. Per-query gains are derived from rounded trec_eval output. The fallback-aware random reference assigns dense retrieval to every mandatory query and uniformly samples the remaining invocations from the eligible queries at the same realized budget. We use 5,000 allocation draws for the feature probes and SciFact evaluation; the original score-gap pilot used 2,000 draws for its initial unmatched-fallback random reference. The hindsight oracle allocates discretionary calls to the largest observed gains at the same budget; it uses judgments and is not deployable.

Paired percentile bootstrap intervals based on 2,000 query resamples quantify adaptive-minus-RRF effectiveness in the original test pilot and SciFact validation. The study's non-inferiority criterion is a lower bound above -0.02. Random-allocation ranges describe the distribution of allocations conditional on the observed query set and budget; they are not population confidence intervals. No claim of measured compute, latency, throughput or energy reduction is made.

## 4. Results

### 4.1 Score-gap pilot (001)

| NFCorpus test method | nDCG@10 | R@100 | R@1000 | Dense calls |
|---|---:|---:|---:|---:|
| BM25 | 0.3218 | 0.2457 | 0.3704 | 0 |
| BGE | 0.3808 | 0.3441 | 0.6669 | 323 |
| Full RRF | 0.3718 | 0.3431 | 0.6615 | 323 |
| Score-gap routing | 0.3563 | 0.3065 | 0.5655 | 219 |
| Fallback-aware random (expected) | 0.357489 | — | — | 219 |

The adaptive policy avoided 104 invocations (32.20%) and its point loss relative to RRF was 0.0155. However, the paired 95% interval was [-0.022867, -0.008377], crossing the allowed loss margin. The original comparison against unconstrained random allocation showed a small advantage, but after matching mandatory fallback the adaptive nDCG@10 was approximately 0.001237 below the expected random allocation. Thus neither the intended statistical non-inferiority nor an advantage over fair random routing was established. Recall also declined relative to RRF, emphasizing the need to inspect metrics beyond nDCG@10.

### 4.2 Development feature experiments (002–003)

| Method | nDCG@10 | Difference from expected matched random | Dense calls |
|---|---:|---:|---:|
| BM25 | 0.287945 | — | 0 |
| BGE | 0.349235 | — | 323 |
| Full RRF | 0.346882 | — | 323 |
| Matched random (expected) | 0.333521 | 0 | 240 |
| Low score gap | 0.332112 | -0.001409 | 240 |
| Low hit count | 0.330016 | -0.003505 | 240 |
| Long query | 0.333819 | +0.000298 | 240 |
| Three-feature ridge | 0.334973 | +0.001452 | 240 |
| Low IDF coverage | 0.336750 | +0.003229 | 240 |
| Ridge plus coverage | 0.336688 | +0.003167 | 240 |
| Matched-budget oracle | 0.361114 | +0.027593 | 240 |

All selective allocations avoid 83 calls (25.70%). Low coverage is the strongest observed lightweight signal, but its result lies inside the central 95% random-allocation range [0.327718, 0.339318]. About 15.02% of random allocations matched or exceeded this score. The augmented ridge model does not outperform the simpler coverage heuristic. Repeated exploration on the same development population makes these results useful for hypothesis formation rather than independent confirmation.

### 4.3 Frozen policy and independent SciFact evaluation (004A–C)

Calibration invokes dense retrieval for 242 of 323 development queries (25.08% reduction). Without changing the policy, SciFact evaluation produces:

| SciFact test method | nDCG@10 | R@100 | R@1000 | Dense calls |
|---|---:|---:|---:|---:|
| BM25 | 0.6789 | 0.9253 | 0.9767 | 0 |
| BGE | 0.7484 | 0.9700 | 0.9933 | 300 |
| Full RRF | 0.7367 | 0.9800 | 0.9933 | 300 |
| Frozen adaptive policy | 0.7373 | 0.9800 | 0.9933 | 290 |
| Matched random (expected) | 0.734732 | — | — | 290 |
| Matched-budget oracle | 0.755767 | — | — | 290 |

The exact mean rounded-per-query difference from RRF is +0.000650, with a paired 95% bootstrap interval [-0.001673, 0.003691]. This meets the selected non-inferiority interval criterion but does not establish improvement. The reduction is only 3.33%, so the combined hypothesis is not supported. Relative to BGE alone the mean difference is -0.011140, interval [-0.034335, 0.011416]. At the realized budget, the adaptive policy exceeds the expected matched random nDCG@10 by 0.002575; 11.1% of the random allocations match or exceed it. This does not provide convincing evidence of superiority. BGE has the highest nDCG@10 among the deployable references on both test collections, although full RRF achieves better recall@100 on SciFact.

## 5. Post-hoc analysis of the transfer failure (004D)

| Measure | NFCorpus development | SciFact test |
|---|---:|---:|
| Eligible queries | 291 | 300 |
| Mandatory fallback queries | 32 | 0 |
| Mean query words (all queries) | 3.38 | 12.51 |
| Median query words (all queries) | 2 | 12 |
| Mean coverage (eligible) | 0.799409 | 0.658876 |
| Median coverage (eligible) | 1.000000 | 0.666104 |
| Coverage = 1 (eligible) | 154 (52.92%) | 16 (5.33%) |
| Spearman: length vs coverage (eligible) | -0.743527 | -0.175439 |
| Spearman: coverage vs RRF gain (eligible) | -0.126595 | -0.222236 |

![Eligible-query coverage distribution](../reference-results/004/diagnostics/coverage_distribution.png)

At the frozen cutoff of 1.0, all incompletely covered queries invoke the dense retriever. Therefore, with 284 such queries and no mandatory fallback on SciFact, no more than 16/300 (5.33%) can skip dense retrieval under this cutoff, regardless of the hash cutoff. This is a direct consequence of the decision rule and observed feature distribution, not a fitted causal explanation. The calibrated policy skips 10 queries, demonstrating that its invocation budget does not transfer.

![Realized dense invocation reduction](../reference-results/004/diagnostics/budget_transfer.png)

The larger average and median query lengths on SciFact are plausible contributors to the lower complete-coverage rate, but within-collection correlations differ substantially. Collection, query formulation, corpus and split are confounded in this comparison. The evidence does not isolate query length as the cause.

Coverage also shows a modest negative association with the incremental benefit of RRF. The 16 fully covered SciFact queries have mean BM25 and RRF nDCG@10 of 0.9741 and 0.9619, respectively. The remaining 284 have means of 0.6623 and 0.7240. These are descriptive groups formed after evaluation; the fully covered group is small. The ten skipped queries tie between BM25 and RRF on eight queries, favor BM25 on one and favor RRF on one. Their net contribution is +0.000650 nDCG@10 across all 300 queries. These results illustrate why a policy that succeeds on a narrow set of easy cases may still fail to produce meaningful invocation reductions.

![Query length distributions](../reference-results/004/diagnostics/query_lengths.png)

## 6. Limitations and future work

Only two collections, a single BM25 configuration, one dense model and one fusion rule were studied. The model snapshot hash and full environment lockfile were not captured, and clean-machine reproduction is outstanding. The study uses offline rankings, so it cannot quantify online term-vector extraction costs, dense encoding costs, cache behavior, parallel retrieval effects, throughput or latency. The evaluation uses rounded metrics and query-level resampling; dependence among queries and differences in relevance judgment structure may affect the uncertainty estimates. The random reference is matched on realized calls, not measured time. The NFCorpus pilot and feature probes are exploratory, and SciFact cannot now serve as an untouched validation set. Dataset and split differences cannot be separated by the current post-hoc analysis. Novelty has not been established through a systematic review.

Future work could compare against established QPP predictors and retrieval-strategy classifiers, use label-independent quantile calibration on a separate representative target stream, and evaluate a budget-aware policy on multiple fresh collections. Such an approach would need to distinguish batch quotas from online budget guarantees, and it would require a frozen protocol before new test evaluation. A live benchmark could then measure actual retrieval-stage and end-to-end latency, including routing overhead, relative to sparse-only, dense-only and full hybrid execution. These are proposed investigations, not completed results.

## 7. Conclusion

Across this sequence of experiments, score gaps and simple regression did not establish a reliable advantage over fair random routing, while IDF-weighted top-document coverage showed a somewhat stronger but inconclusive exploratory signal. The frozen coverage policy retained nDCG@10 relative to full RRF on SciFact but missed the intended invocation-reduction target by a substantial margin. The observed shift in the mass of fully covered queries explains this budget-transfer failure under the chosen cutoff. The central finding is bounded: for the tested pipeline and collections, a fixed threshold can preserve effectiveness yet fail to provide the intended resource-use proxy after transfer. More robust calibration and actual runtime evaluation remain open research questions.

## Reproducibility and provenance

The [setup guide](setup.md), [reproduction log](reproduction-log.md), [experiment pages](experiments/) and [reference results](../reference-results/README.md) provide the supporting record. Key experimental revisions: Pyserini [`3e71c1d`](https://github.com/castorini/pyserini/commit/3e71c1dbfd3f85238508d01ffd340c4586600def), Anserini [`5aca3c2`](https://github.com/castorini/anserini/commit/5aca3c20074f0b8c09e07fa4e802dabc104011f5), frozen policy [`ef52029`](https://github.com/Samkaypro/adaptive-hybrid-retrieval/commit/ef52029fc5489fe8b451224bc5707933173e5c83), baseline generation [`8554ea4`](https://github.com/Samkaypro/adaptive-hybrid-retrieval/commit/8554ea4eb62e3309ba2a6ccfc6d23723a0b49cd4), independent evaluation [`fc0903f`](https://github.com/Samkaypro/adaptive-hybrid-retrieval/commit/fc0903f3e1019e2288b0fb93af3af4cd5c6f0d06), and corrected diagnostic execution [`0e66b74`](https://github.com/Samkaypro/adaptive-hybrid-retrieval/commit/0e66b743ee00be71c056d510b1c6b067f1c42c54). The initial experiments preceded the first research-repository commit; their local execution is recorded without retroactive code attribution. The corrected diagnostic run reproduced the original statistical report exactly apart from the recorded code revision. Input hashes and evaluation details are preserved in the individual reports. All reported retrieval experiments are author-reported runs on an Apple M4 MacBook Pro, not independent third-party reproductions.

The implementation and manuscript were developed with AI assistance and require the author's review. The study is independent; no supervision, institutional affiliation or peer-review outcome is implied.

## References

1. Negar Arabzadeh, Xinyi Yan and Charles L. A. Clarke. 2021. *Predicting Efficiency/Effectiveness Trade-offs for Dense vs. Sparse Retrieval Strategy Selection*. CIKM. [DOI](https://doi.org/10.1145/3459637.3482159) · [Preprint](https://arxiv.org/abs/2109.10739).
2. Adrian-Gabriel Chifu, Sébastien Déjean, Josiane Mothe, Moncef Garouani, Diego Ortiz and Md Zia Ullah. 2025. *Uncovering the Limitations of Query Performance Prediction: Failures, Insights, and Implications for Selective Query Processing*. [arXiv preprint](https://arxiv.org/abs/2504.01101).
3. Pavel Posokhov, Stepan Skrylnikov, Sergei Masliukhin, Alina Zavgorodniaia, Olesia Koroteeva and Yuri Matveev. 2026. *Query-Adaptive Hybrid Search*. Machine Learning and Knowledge Extraction 8(4), 91. [DOI](https://doi.org/10.3390/make8040091).
4. Nandan Thakur, Nils Reimers, Andreas Rücklé, Abhishek Srivastava and Iryna Gurevych. 2021. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*. NeurIPS Datasets and Benchmarks. [Paper](https://arxiv.org/abs/2104.08663).
5. Vera Boteva, Demian Gholipour, Artem Sokolov and Stefan Riezler. 2016. *A Full-Text Learning to Rank Dataset for Medical Information Retrieval*. ECIR. [Dataset and citation](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/).
6. David Wadden, Shanchuan Lin, Kyle Lo, Lucy Lu Wang, Madeleine van Zuylen, Arman Cohan and Hannaneh Hajishirzi. 2020. *Fact or Fiction: Verifying Scientific Claims*. EMNLP. [ACL Anthology](https://aclanthology.org/2020.emnlp-main.609/).
7. Ehsan Kamalloo, Nandan Thakur, Carlos Lassance, Xueguang Ma, Jheng-Hong Yang and Jimmy Lin. 2024. *Resources for Brewing BEIR: Reproducible Reference Models and Statistical Analyses*. SIGIR, 1431–1440. [DOI](https://doi.org/10.1145/3626772.3657862).
8. Jimmy Lin, Xueguang Ma, Sheng-Chieh Lin, Jheng-Hong Yang, Ronak Pradeep and Rodrigo Nogueira. 2021. *Pyserini: A Python Toolkit for Reproducible Information Retrieval Research with Sparse and Dense Representations*. SIGIR, 2356–2362. [DOI](https://doi.org/10.1145/3404835.3463238).
9. Gordon V. Cormack, Charles L. A. Clarke and Stefan Büttcher. 2009. *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. SIGIR, 758–759. [DOI](https://doi.org/10.1145/1571941.1572114).
