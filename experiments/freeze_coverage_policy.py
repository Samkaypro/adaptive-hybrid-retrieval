#!/usr/bin/env python3

"""Experiment 004A: Freeze a per-query coverage routing policy.

Calibration uses NFCorpus development features only.
No relevance scores are used to select the cutoff.
"""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

SEED = 20261219
BUDGET = 0.75
PRECISION = 12

OVERLAP = "are avocados good for you?"


def normalize(text):
    return " ".join(text.casefold().split())


def query_hash(text):
    value = f"{SEED}:{normalize(text)}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def routing_key(coverage, query):
    return (
        round(float(coverage), PRECISION),
        query_hash(query)
    )


def calibrate(rows):
    mandatory = [
        r for r in rows
        if r["hits"] < 2
    ]

    eligible = [
        r for r in rows
        if r["hits"] >= 2
    ]

    target = math.floor(len(rows) * BUDGET)

    optional = target - len(mandatory)

    if not 0 < optional <= len(eligible):
        raise ValueError("Invalid calibration budget")

    keys = Counter(
        routing_key(r["coverage"], r["query"])
        for r in eligible
    )

    selected = 0
    cutoff = None

    for key, count in sorted(keys.items()):
        if selected + count > optional:
            break

        selected += count
        cutoff = key

    if cutoff is None:
        raise ValueError("Unable to establish cutoff")

    calls = len(mandatory) + selected

    return {
        "coverage_threshold": cutoff[0],
        "hash_cutoff": cutoff[1],
        "calibration_queries": len(rows),
        "mandatory_fallback_calls": len(mandatory),
        "discretionary_calls": selected,
        "target_dense_calls": target,
        "calibration_dense_calls": calls,
        "calibration_dense_rate": calls / len(rows),
        "calibration_dense_reduction": 1 - calls / len(rows)
    }


def should_route(hits, coverage, query, policy):
    if hits < 2:
        return True

    key = routing_key(coverage, query)

    cutoff = (
        policy["coverage_threshold"],
        policy["hash_cutoff"]
    )

    return key <= cutoff


def self_test():
    rows = [
        {"query": f"query {i}", "hits": 10,
         "coverage": i / 10}
        for i in range(1, 10)
    ]

    rows.append({
        "query": "fallback",
        "hits": 0,
        "coverage": None
    })

    policy = calibrate(rows)

    calls = sum(
        should_route(
            r["hits"],
            r["coverage"],
            r["query"],
            policy
        )
        for r in rows
    )

    assert calls == 7

    assert query_hash(" Example QUERY ") == query_hash(
        "example query"
    )

    assert should_route(0, None, "fallback", policy)

    print("PASS: calibration and routing self-tests")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--self-test", action="store_true")

    parser.add_argument("--dev-csv", type=Path)

    parser.add_argument("--features", type=Path)

    parser.add_argument("--output", type=Path)

    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if not all([args.dev_csv, args.features, args.output]):
        parser.error(
            "--dev-csv, --features and --output are required"
        )

    if args.output.exists():
        raise FileExistsError(args.output)

    original = read_csv(args.dev_csv)

    dev = [
        r for r in original
        if normalize(r["query"]) != OVERLAP
    ]

    feature_rows = read_csv(args.features)

    features = {
        r["qid"]: r
        for r in feature_rows
    }

    assert len(original) == 324
    assert len(dev) == 323
    assert len(features) == len(feature_rows) == 323

    assert set(features) == {
        r["qid"] for r in dev
    }

    rows = []

    for r in dev:
        f = features[r["qid"]]

        hits = int(r["bm25_hits"])

        assert hits == int(f["bm25_hits"])

        coverage = None

        if hits >= 2:
            coverage = float(f["idf_coverage"])

            assert math.isfinite(coverage)

            assert 0 <= coverage <= 1

        rows.append({
            "query": r["query"],
            "hits": hits,
            "coverage": coverage
        })

    policy = calibrate(rows)

    policy.update({
        "experiment": "004A",
        "calibration_dataset": "NFCorpus development",
        "evaluation_dataset": "SciFact test",
        "seed": SEED,
        "coverage_precision": PRECISION,
        "calibration_budget": BUDGET,
        "mandatory_fallback": "bm25_hits < 2",
        "tie_breaker": "SHA256 of seeded normalized query",
        "rrf_k": 60,
        "retrieval_depth": 1000,
        "loss_margin": 0.02,
        "dev_csv_sha256": sha256(args.dev_csv),
        "features_sha256": sha256(args.features),
        "evaluation_status": "not evaluated"
    })

    actual_calls = sum(
        should_route(
            r["hits"],
            r["coverage"],
            r["query"],
            policy
        )
        for r in rows
    )

    assert actual_calls == policy["calibration_dense_calls"]

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    args.output.write_text(
        json.dumps(policy, indent=2) + "\n",
        encoding="utf-8"
    )

    print(json.dumps(policy, indent=2))

    print("PASS: frozen policy saved")


if __name__ == "__main__":
    main()
