# Semantic vs. Fixed-Size Chunking in RAG

BSc AI thesis project, Radboud University. Compares two chunking strategies
(fixed-size vs. semantic) in a RAG pipeline built for a virtual supermarket
guide. This repo only covers the Python evaluation side - no Unity code here.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # add your OPENAI_API_KEY
```

Python 3.10. Heads up: ragas==0.4.3 doesn't work on Python 3.14.

## Pipeline

- Fixed-size: 256-token chunks, 50-token overlap (47 chunks)
- Semantic: split on structural dividers, 500-token max (99 chunks)
- Embeddings: all-mpnet-base-v2
- Vector DB: ChromaDB (HNSW, cosine, top-k=5)
- LLM: GPT-4o-mini, temp 0
- Judge: GPT-4o-mini, rubric scoring

## How to reproduce

1. `pipeline/fixed_chunker.py` and `pipeline/semantic_chunker.py` chunk the
   guidebook two ways
2. `pipeline/indexer.py` builds the ChromaDB index
3. `evaluation/evaluate.py` runs retrieval + generation against the 150 QA
   pairs in `data/qa_dataset.json`
4. `evaluation/thesis_results.ipynb` has the stats and final tables
   (Wilcoxon signed-rank, paired, n=150)

## Data

- `data/guidebook.txt` — the knowledge base
- `data/qa_dataset.json` — 150 QA pairs across 5 categories
- `data/chunks_fixed.json` / `chunks_semantic.json` — precomputed chunks

## Metrics

Recall@k, MRR@k, rubric accuracy, hallucination rate, RAGAS faithfulness,
citation faithfulness (Wallat et al., 2025), context precision/recall, latency.

## Hardware

MacBook Pro 2020, Apple M1, 8-core, 8GB RAM. All latency numbers in
`evaluation/indexing_latency.json` and the results CSVs were measured on this
machine.
