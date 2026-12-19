#!/bin/bash

set -euo pipefail

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"

ROOT="${PYSERINI_ROOT:-$PROJECT/../pyserini}"

WORK="$PROJECT/results/experiment-004/scifact-baselines"

PYTHON="$CONDA_PREFIX/bin/python"

EXPECTED_REV="3e71c1dbfd3f85238508d01ffd340c4586600def"

test "${CONDA_DEFAULT_ENV:-}" = "pyserini"

test "$(git -C "$ROOT" rev-parse HEAD)" = "$EXPECTED_REV"

git -C "$PROJECT" diff --exit-code \
  ef52029fc5489fe8b451224bc5707933173e5c83 \
  -- configs/coverage-policy-v1.json

if [[ -e "$WORK" ]]; then
    echo "Output directory already exists: $WORK"
    echo "Preserve previous results before retrying."
    exit 1
fi

mkdir -p "$WORK"

cd "$WORK"

echo "===== DOWNLOAD SCIFACT ====="

curl -fL --retry 3 \
  https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip \
  -o scifact.zip

echo "===== VERIFY DATASET ====="

test "$(md5 -q scifact.zip)" = \
  "5f7d1de60b170fc8027bb7898e2efca1"

unzip -q scifact.zip

echo "===== PREPARE CORPUS ====="

"$PYTHON" - <<'PY'
import json
from pathlib import Path

dataset = Path("scifact")
corpus_dir = dataset / "pyserini-corpus"
corpus_dir.mkdir()

documents = set()
queries = set()

with (dataset / "corpus.jsonl").open() as src:
    with (corpus_dir / "docs.jsonl").open("w") as dst:
        for line in src:
            row = json.loads(line)
            docid = str(row["_id"])

            assert docid not in documents
            documents.add(docid)

            contents = row.get("title", "") + " " + row["text"]

            dst.write(json.dumps({
                "id": docid,
                "contents": contents
            }) + "\n")

with (dataset / "queries.jsonl").open() as src:
    with (dataset / "queries.tsv").open("w") as dst:
        for line in src:
            row = json.loads(line)
            qid = str(row["_id"])

            assert qid not in queries
            queries.add(qid)

            text = row["text"]
            text = text.replace("\t", " ")
            text = text.replace("\n", " ")
            text = text.replace("\r", " ")

            dst.write(f"{qid}\t{text}\n")

assert len(documents) == 5183

print("Corpus documents:", len(documents))
print("Total queries:", len(queries))
print("PASS: SciFact corpus prepared")
PY

mkdir -p indexes runs

echo "===== BUILD BM25 INDEX ====="

"$PYTHON" -m pyserini.index.lucene \
  --collection JsonCollection \
  --input scifact/pyserini-corpus/ \
  --index indexes/lucene.scifact \
  --generator DefaultLuceneDocumentGenerator \
  --storePositions \
  --storeDocvectors \
  --storeRaw

echo "===== GENERATE BM25 RANKINGS ====="

"$PYTHON" -m pyserini.search.lucene \
  --index indexes/lucene.scifact \
  --topics scifact/queries.tsv \
  --output runs/bm25.scifact.trec \
  --hits 1000 \
  --bm25 \
  --threads 4 \
  --batch-size 16

echo "===== BUILD BGE FAISS INDEX ====="

"$PYTHON" -m pyserini.encode \
  input \
    --corpus scifact/corpus.jsonl \
    --fields title text \
  output \
    --embeddings indexes/scifact.bge-base-en-v1.5 \
    --to-faiss \
  encoder \
    --encoder BAAI/bge-base-en-v1.5 \
    --l2-norm \
    --device cpu \
    --pooling mean \
    --fields title text \
    --batch 32

echo "===== GENERATE BGE RANKINGS ====="

"$PYTHON" -m pyserini.search.faiss \
  --encoder-class auto \
  --encoder BAAI/bge-base-en-v1.5 \
  --l2-norm \
  --pooling mean \
  --device cpu \
  --index indexes/scifact.bge-base-en-v1.5 \
  --topics scifact/queries.tsv \
  --output runs/bge.scifact.trec \
  --batch 32 \
  --threads 4 \
  --hits 1000

echo "===== RECORD INPUT CHECKSUMS ====="

shasum -a 256 \
  scifact.zip \
  scifact/corpus.jsonl \
  scifact/queries.jsonl \
  scifact/queries.tsv \
  runs/bm25.scifact.trec \
  runs/bge.scifact.trec \
  > checksums.sha256

git -C "$ROOT" rev-parse HEAD > pyserini-revision.txt

git -C "$PROJECT" rev-parse HEAD > research-revision.txt

echo "===== GENERATED RANKINGS ====="

wc -l runs/*.trec

ls -lh runs/

echo "PASS: SciFact baseline generation completed"
