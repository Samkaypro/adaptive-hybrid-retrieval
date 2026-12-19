#!/usr/bin/env python3
"""Experiment 003: IDF-weighted lexical coverage, development-only.
Compare the original three-feature ridge router with a single added feature.
Uses saved development BM25 rankings and the existing NFCorpus Lucene index.
No dense inference or test-label access. Fixed fold quotas are offline only.
"""
import argparse
import csv
import json
import math
import random
import subprocess
import hashlib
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


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def coverage(tokens, doc_terms, df, n):
    # Unique analyzed query terms; do not stem terms a second time.
    terms = set(tokens)
    if not terms:
        raise ValueError("No analyzed query terms for an eligible query")
    weights = {}
    for term in terms:
        d = df.get(term, 0)
        if not 0 <= d <= n:
            raise ValueError(f"Invalid document frequency for {term}")
        weights[term] = math.log1p((n - d + 0.5) / (d + 0.5))
    return math.fsum(weights[t] for t in terms if t in doc_terms) / math.fsum(weights.values())


def extract_features(rows, run, reader):
    # Use stored ranks, as in Experiment 001. Validate hit counts and score gaps.
    wanted = {r["qid"]: r for r in rows}
    groups = defaultdict(list)
    with run.open() as f:
        for line in f:
            qid, _, docid, rank, score, _ = line.split()
            if qid not in wanted:
                continue
            groups[qid].append((int(rank), docid, float(score)))
    n = int(reader.stats()["documents"])
    if n != 3633:
        raise ValueError(f"Expected 3633 NFCorpus documents, got {n}")
    # The iterator returns already-analyzed terms and exact DFs.
    df = {t.term: int(t.df) for t in reader.terms()}
    if not df:
        raise ValueError("Index returned no term statistics")
    doc_cache = {}
    out = []
    for row in rows:
        qid = row["qid"]
        ranked = sorted(groups[qid])
        count = int(row["bm25_hits"])
        if len(ranked) != count or [r[0] for r in ranked] != list(range(1, count+1)):
            raise ValueError(f"BM25 run/CSV hit mismatch: {qid}")
        if len({r[1] for r in ranked}) != count:
            raise ValueError(f"Duplicate BM25 documents: {qid}")
        if count < 2:
            # These are forced fallback queries; the feature is unused.
            out.append({"qid": qid, "bm25_hits": count, "top_doc": ranked[0][1] if ranked else "",
                        "analyzed_terms": "", "missing_terms": "", "idf_coverage": None})
            continue
        gap = max(0.0, (ranked[0][2] - ranked[1][2]) / max(abs(ranked[0][2]), 1e-12))
        if not math.isclose(gap, float(row["bm25_gap"]), rel_tol=1e-9, abs_tol=1e-10):
            raise ValueError(f"BM25 score-gap mismatch: {qid}")
        docid = ranked[0][1]
        if docid not in doc_cache:
            vector = reader.get_document_vector(docid)
            if not vector:
                raise ValueError(f"Missing/empty document vector: {docid}")
            doc_cache[docid] = set(vector)
        tokens = set(reader.analyze(row["query"]))
        terms = doc_cache[docid]
        out.append({"qid": qid, "bm25_hits": count, "top_doc": docid,
                    "analyzed_terms": " ".join(sorted(tokens)),
                    "missing_terms": " ".join(sorted(tokens - terms)),
                    "idf_coverage": coverage(tokens, terms, df, n)})
    return out, {"documents": n, "distinct_index_terms": len(df), "document_vectors_read": len(doc_cache)}


def self_test():
    import tempfile
    from types import SimpleNamespace
    class Reader:
        def stats(self): return {"documents": 3633}
        def terms(self): return iter([SimpleNamespace(term="common", df=2000), SimpleNamespace(term="rare", df=1)])
        def analyze(self, q): return q.split()
        def get_document_vector(self, d): return {"common": 1}
    assert coverage(["common"], {"common"}, {"common": 2000}, 3633) == 1
    assert coverage(["rare"], {"common"}, {"rare": 1}, 3633) == 0
    assert coverage(["common", "rare", "rare"], {"common"}, {"common": 2000, "rare": 1}, 3633) < .5
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "dev.bm25.trec"
        run.write_text("q1 Q0 d1 1 4 BM25\nq1 Q0 d2 2 2 BM25\n")
        rows = [{"qid":"q1", "query":"common rare", "bm25_hits":"2", "bm25_gap":"0.5"},
                {"qid":"q2", "query":"none", "bm25_hits":"0", "bm25_gap":"0"}]
        feat, meta = extract_features(rows, run, Reader())
        assert 0 < feat[0]["idf_coverage"] < .5 and feat[1]["idf_coverage"] is None
        assert feat[0]["missing_terms"] == "rare" and meta["document_vectors_read"] == 1
    print("PASS: coverage formula, unique terms, run alignment, fallback and mock-index checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev_csv", type=Path, nargs="?")
    parser.add_argument("--pyserini-root", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/experiment-003/lexical_coverage.json"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.dev_csv is None or args.pyserini_root is None:
        parser.error("dev_csv and --pyserini-root are required")
    feature_path = args.output.with_name("lexical_features.csv")
    if args.output.exists() or feature_path.exists():
        raise FileExistsError("Output already exists; choose a new output directory")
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
    # Keep the exact same rows, folds and quota as Experiment 002.
    root = args.pyserini_root.resolve()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != "3e71c1dbfd3f85238508d01ffd340c4586600def":
        raise ValueError(f"Unexpected Pyserini revision: {revision}")
    from pyserini.index.lucene import LuceneIndexReader
    import pyserini
    if not Path(pyserini.__file__).resolve().is_relative_to(root):
        raise ValueError(f"Imported wrong Pyserini: {pyserini.__file__}")
    run = args.dev_csv.with_name("dev.bm25.trec")
    index_path = root / "indexes/lucene.nfcorpus"
    if not index_path.is_dir():
        raise FileNotFoundError(index_path)
    print("Extracting IDF-weighted query coverage from the top BM25 document...", flush=True)
    feature_rows, index_meta = extract_features(rows, run, LuceneIndexReader(str(index_path)))
    cov = np.array([r["idf_coverage"] if r["idf_coverage"] is not None else 0.0 for r in feature_rows])
    assert np.isfinite(cov).all() and ((cov >= 0) & (cov <= 1 + 1e-12)).all()
    # These three features are available after BM25; no dense scores used.
    features = np.column_stack([np.log1p(hits), gap, np.log1p(length)])
    augmented = np.column_stack([features, cov])
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[normalized(row["query"])].append(i)
    keys = sorted(groups)
    random.Random(SEED).shuffle(keys)
    folds = [[] for _ in range(FOLDS)]
    for j, key in enumerate(keys):
        folds[j % FOLDS].extend(groups[key])

    methods = ["low_gap", "low_hit_count", "long_query", "ridge_gain", "low_idf_coverage", "ridge_plus_coverage"]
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
        y = gain[train]
        def predict(matrix):
            x = matrix[train]
            mu, sd = x.mean(axis=0), x.std(axis=0)
            sd[sd == 0] = 1
            z = (x - mu) / sd
            coef = np.linalg.solve(z.T @ z + RIDGE * np.eye(z.shape[1]),
                                   z.T @ (y - y.mean()))
            return y.mean() + ((matrix[eligible] - mu) / sd) @ coef
        scores = {
            "low_gap": -gap[eligible],
            "low_hit_count": -hits[eligible],
            "long_query": length[eligible],
            "ridge_gain": predict(features),
            "low_idf_coverage": -cov[eligible],
            "ridge_plus_coverage": predict(augmented),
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
    # Validate reproduction of the old router before interpreting the new feature.
    if total_calls != 240 or not math.isclose(values["ridge_gain"]["ndcg10"], 0.3349727554179567, abs_tol=1e-10):
        raise ValueError("Experiment 002 reference did not reproduce; investigate before interpreting")
    eligible_cov = cov[hits >= 2]
    result = {
        "experiment": "003: top-document IDF-weighted query coverage",
        "inputs": {"dev_csv_sha256": sha256(args.dev_csv), "dev_bm25_run_sha256": sha256(run),
                   "pyserini_revision": revision, "index": str(index_path)},
        "index_metadata": index_meta,
        "coverage_eligible_summary": {"count": len(eligible_cov), "min": float(eligible_cov.min()),
                    "mean": float(eligible_cov.mean()), "max": float(eligible_cov.max()),
                    "exactly_one": int(np.sum(np.isclose(eligible_cov, 1, rtol=0, atol=1e-12)))},
        "augmented_minus_original_ridge": values["ridge_plus_coverage"]["ndcg10"] - values["ridge_gain"]["ndcg10"],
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
            "Dense calls are a proxy, not measured runtime; term-vector extraction adds overhead.",
            "Repeated exploratory development probes are not independent confirmation.",
            "Top-document coverage measures lexical presence, not relevance or semantic coverage."
        ]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with feature_path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(feature_rows[0]))
        writer.writeheader()
        writer.writerows(feature_rows)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"PASS: saved {args.output}")


if __name__ == "__main__":
    main()
