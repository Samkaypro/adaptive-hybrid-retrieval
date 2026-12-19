# Setup and baseline reproduction

## Reported experimental environment

| Component | Version / configuration |
|---|---|
| Hardware | Apple M4 MacBook Pro, 16 GiB RAM |
| OS / architecture | macOS 27.0 / ARM64 |
| Python | 3.12.8, Conda environment `pyserini` |
| Java shell | 21.0.12.1 |
| PyTorch | 2.15.0 |
| Transformers | 5.27.1 |
| Faiss | 1.14.3 |
| NumPy | 2.5.5 (confirmed for probe 002) |
| Pyserini | [`3e71c1d`](https://github.com/castorini/pyserini/commit/3e71c1dbfd3f85238508d01ffd340c4586600def) |
| Anserini backend | [`5aca3c2`](https://github.com/castorini/anserini/commit/5aca3c20074f0b8c09e07fa4e802dabc104011f5), 2.4.1-SNAPSHOT fat JAR |

The original setup was built during the Castorini onboarding. The full clean-machine setup has not been independently validated by this project. Use the pinned upstream [Pyserini repository](https://github.com/castorini/pyserini/tree/3e71c1dbfd3f85238508d01ffd340c4586600def) and [Anserini developer installation instructions](https://github.com/castorini/anserini/blob/5aca3c20074f0b8c09e07fa4e802dabc104011f5/docs/installation-dev.md). Follow their Apple Silicon/Conda and development installation instructions, using the above revisions. Ensure editable Pyserini imports from the pinned checkout, and install the matching Anserini fat JAR in `pyserini/resources/jars/` (exactly one matching fat JAR). No new dependencies are required in the author's existing environment. The broad Python suite was not verified as passing; do not claim a clean full-suite run.

## Verify existing setup

```bash
conda activate pyserini
export PYSERINI_ROOT=/absolute/path/to/pyserini
python --version
java -version
git -C "$PYSERINI_ROOT" rev-parse HEAD
python -c 'import pyserini, numpy; print(pyserini.__file__); print(numpy.__version__)'
ls "$PYSERINI_ROOT"/pyserini/resources/jars/anserini-*-fatjar.jar
```

The scripts expect these inputs relative to `PYSERINI_ROOT`:

```text
collections/nfcorpus/corpus.jsonl
collections/nfcorpus/queries.jsonl
collections/nfcorpus/qrels/dev.tsv
collections/nfcorpus/qrels/test.tsv
runs/run.beir-bm25.nfcorpus.txt
runs/run.beir.bge-base-en-v1.5.nfcorpus.txt
indexes/lucene.nfcorpus/                # for 003, including stored document vectors
pyserini/resources/jars/anserini-*-fatjar.jar
```

If these already exist, skip baseline generation. Verify recorded hashes in [001 report](../reference-results/001/report.json); different hashes need investigation, even if scores match.

## Generate baseline artifacts if missing

The commands below follow the pinned [NFCorpus exercise](https://github.com/castorini/pyserini/blob/3e71c1dbfd3f85238508d01ffd340c4586600def/docs/experiments-nfcorpus.md) and [sparse/dense conceptual exercise](https://github.com/castorini/pyserini/blob/3e71c1dbfd3f85238508d01ffd340c4586600def/docs/conceptual-framework2.md). Run them in a prepared experimental checkout; do not overwrite existing runs or indexes. These are reconstruction instructions, not a new end-to-end verification on a clean machine.

```bash
cd "$PYSERINI_ROOT"
mkdir -p collections indexes runs
wget https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip -P collections
unzip collections/nfcorpus.zip -d collections
python - <<'PYCODE'
import json
from pathlib import Path
p = Path('collections/nfcorpus')
with (p/'queries.jsonl').open() as f, (p/'queries.tsv').open('x') as out:
    for line in f:
        row = json.loads(line)
        out.write(row['_id'] + '\t' + row['text'] + '\n')
(p/'pyserini-corpus').mkdir(exist_ok=True)
with (p/'corpus.jsonl').open() as f, (p/'pyserini-corpus/docs.jsonl').open('x') as out:
    for line in f:
        row = json.loads(line)
        out.write(json.dumps({'id': row['_id'], 'contents': row['title']+' '+row['text']})+'\n')
PYCODE
```

```bash
python -m pyserini.index.lucene \
  --collection JsonCollection --input collections/nfcorpus/pyserini-corpus/ \
  --index indexes/lucene.nfcorpus --generator DefaultLuceneDocumentGenerator \
  --storePositions --storeDocvectors --storeRaw
python -m pyserini.search.lucene \
  --index indexes/lucene.nfcorpus --topics collections/nfcorpus/queries.tsv \
  --output runs/run.beir-bm25.nfcorpus.txt --hits 1000 --bm25 \
  --threads 4 --batch-size 16
python -m pyserini.encode \
  input --corpus collections/nfcorpus/corpus.jsonl --fields title text \
  output --embeddings indexes/nfcorpus.bge-base-en-v1.5 --to-faiss \
  encoder --encoder BAAI/bge-base-en-v1.5 --l2-norm --device cpu \
  --pooling mean --fields title text --batch 32
python -m pyserini.search.faiss \
  --encoder-class auto --encoder BAAI/bge-base-en-v1.5 --l2-norm --pooling mean \
  --index indexes/nfcorpus.bge-base-en-v1.5 --topics collections/nfcorpus/queries.tsv \
  --output runs/run.beir.bge-base-en-v1.5.nfcorpus.txt --batch 128 --threads 8 --hits 1000
```

Expected corpus: 3,633 documents, 3,237 total query IDs, 324 development and 323 test query IDs. Experiment 001 reads original TSV qrels, converts them to TREC format and verifies the original test metrics (BM25 0.3218 / 0.2457 / 0.3704; BGE 0.3808 / 0.3441 / 0.6669 for nDCG@10 / R@100 / R@1000). It stops if they do not match.

Model snapshot hashes for the BGE run and a full dependency lockfile were not captured in the supplied experimental evidence. Record those on a future controlled reproduction. Do not invent them.


## Visualization dependency

Experiment 004D uses Matplotlib 3.11.2.

Install if required:

    python -m pip install matplotlib==3.11.2

