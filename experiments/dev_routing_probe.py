#!/usr/bin/env python3
"""Exploratory grouped cross-validation on development data only.

The fixed per-fold allocation is an offline diagnostic, not a deployable
per-query threshold. Never pass test_per_query.csv to this script.
"""
import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20261219
FOLDS = 5
BUDGET = 0.75
RIDGE = 10.0
OVERLAP = "are avocados good for you?"
DRAWS = 5000


def normalized(text):
    return " ".join(text.casefold().split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev_csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("dev_routing_probe.json"))
    args = parser.parse_args()
    if args.dev_csv.name != "dev_per_query.csv":
        raise ValueError("Use the original dev_per_query.csv only.")
    with args.dev_csv.open(newline="", encoding="utf-8") as f:
        original = list(csv.DictReader(f))
    assert len(original) == 324 and len({r["qid"] for r in original}) == 324
    rows = sorted((r for r in original if normalized(r["query"]) != OVERLAP),
                  key=lambda r: r["qid"])
    n = len(rows)
    hits = np.array([int(r["bm25_hits"]) for r in rows])
    gap = np.array([float(r["bm25_gap"]) for r in rows])
    length = np.array([len(r["query"].split()) for r in rows])
    bm = np.array([float(r["bm25_ndcg_cut_10"]) for r in rows])
    rrf = np.array([float(r["rrf_ndcg_cut_10"]) for r in rows])
    bge = np.array([float(r["bge_ndcg_cut_10"]) for r in rows])
    gain = rrf - bm
    assert np.isfinite(gain).all() and np.isfinite(gap).all()
    # These three features are available after BM25; no dense scores used.
    features = np.column_stack([np.log1p(hits), gap, np.log1p(length)])
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[normalized(row["query"])].append(i)
    keys = sorted(groups)
    random.Random(SEED).shuffle(keys)
    folds = [[] for _ in range(FOLDS)]
    for j, key in enumerate(keys):
        folds[j % FOLDS].extend(groups[key])

    methods = ["low_gap", "low_hit_count", "long_query", "ridge_gain"]
    selected = {m: [] for m in methods}
    details = []
    random_blocks = []
    oracle_gain = 0.0
    expected_gain = 0.0
    total_calls = 0
    fallback_calls = 0
    for fold, indices in enumerate(folds):
        held = np.array(sorted(indices), dtype=int)
        train = np.array(sorted(set(range(n)) - set(indices)), dtype=int)
        assert not ({normalized(rows[i]["query"]) for i in train} &
                    {normalized(rows[i]["query"]) for i in held})
        train = train[hits[train] >= 2]
        mandatory = held[hits[held] < 2]
        eligible = held[hits[held] >= 2]
        k = math.floor(BUDGET * len(held)) - len(mandatory)
        if not 0 <= k <= len(eligible):
            raise ValueError("Fallback calls exceed the fold budget.")
        fallback_calls += len(mandatory)
        total_calls += k + len(mandatory)
        # All normalization and fitting use training folds only.
        x = features[train]
        mu, sd = x.mean(axis=0), x.std(axis=0)
        sd[sd == 0] = 1
        z = (x - mu) / sd
        y = gain[train]
        coef = np.linalg.solve(z.T @ z + RIDGE * np.eye(z.shape[1]),
                               z.T @ (y - y.mean()))
        predicted = y.mean() + ((features[eligible] - mu) / sd) @ coef
        scores = {
            "low_gap": -gap[eligible],
            "low_hit_count": -hits[eligible],
            "long_query": length[eligible],
            "ridge_gain": predicted,
        }
        fold_record = {"fold": fold + 1, "queries": len(held),
                       "fallback_calls": len(mandatory),
                       "discretionary_calls": k, "ndcg10": {}}
        for method, score in scores.items():
            # Query ID breaks ties deterministically, without relevance labels.
            order = sorted(range(len(eligible)),
                           key=lambda j: (-float(score[j]), rows[eligible[j]]["qid"]))
            chosen = mandatory.tolist() + eligible[order[:k]].tolist()
            selected[method].extend(chosen)
            fold_record["ndcg10"][method] = float(
                (bm[held].sum() + gain[chosen].sum()) / len(held))
        fixed = float(gain[mandatory].sum())
        optional = gain[eligible].tolist()
        expected_gain += fixed + (k * float(np.mean(optional)) if optional else 0.0)
        oracle_gain += fixed + sum(sorted(optional, reverse=True)[:k])
        random_blocks.append((fixed, optional, k))
        details.append(fold_record)

    base = float(bm.mean())
    expected = base + expected_gain / n
    rng = random.Random(SEED)
    draws = sorted(base + sum(fixed + sum(rng.sample(g, k))
                              for fixed, g, k in random_blocks) / n
                   for _ in range(DRAWS))
    values = {}
    for method, chosen in selected.items():
        assert len(chosen) == len(set(chosen)) == total_calls
        score = base + float(gain[chosen].sum()) / n
        values[method] = {
            "ndcg10": score,
            "delta_vs_fallback_random": score - expected,
            "random_fraction_at_least_as_good": sum(v >= score for v in draws) / DRAWS,
        }
    result = {
        "scope": "development only; exploratory, grouped held-out folds; no test tuning",
        "original_queries": len(original),
        "excluded_known_cross_split_text": len(original) - n,
        "queries": n, "normalized_query_groups": len(groups),
        "seed": SEED, "folds": FOLDS, "per_fold_budget": BUDGET,
        "dense_calls": total_calls, "fallback_calls": fallback_calls,
        "dense_call_reduction": 1 - total_calls / n,
        "ridge_alpha": RIDGE,
        "bm25_ndcg10": base, "bge_ndcg10": float(bge.mean()),
        "always_rrf_ndcg10": float(rrf.mean()),
        "fallback_random_expected_ndcg10": expected,
        "random_allocation_central_95pct_range": [draws[int(.025 * DRAWS)],
                                                  draws[int(.975 * DRAWS) - 1]],
        "oracle_matched_fold_budget_ndcg10": base + oracle_gain / n,
        "methods": values, "fold_details": details,
        "limitations": [
            "Development data already used in Experiment 001; exploratory only.",
            "Fixed held-out fold quotas assume batch allocation, not online routing.",
            "The random range describes allocations, not sampling confidence intervals.",
            "Per-query gains use rounded trec_eval output.",
            "Dense calls are a proxy, not measured runtime."
        ]
    }
    if args.output.exists():
        raise FileExistsError(f"Will not overwrite {args.output}")
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"PASS: saved {args.output}")


if __name__ == "__main__":
    main()
