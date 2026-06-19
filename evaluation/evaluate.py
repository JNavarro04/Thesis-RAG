
    # evaluate.py
#
# Full evaluation pipeline for both chunking strategies.
#
# For each of the 150 QA questions, for both collections:
#   1. Embeds the question and retrieves top-5 chunks from ChromaDB
#   2. Computes retrieval metrics: Recall@k, MRR@k, similarity score
#   3. Generates an answer with GPT-4o-mini using the retrieved chunks
#   4. Generates a second answer WITHOUT context (for citation faithfulness)
#   5. Judges the answer with a rubric score 0-3 and hallucination flag
#   6. Scores with four RAGAS metrics
#
# Everything is computed in one pass per collection — the question is only
# embedded once and retrieval results are shared between steps 2 and 3.
#
# Outputs:
#   evaluation/results/results_retrieval.csv
#   evaluation/results/results_generation.csv

import json
import time
import csv
import sys
import asyncio
import statistics
import numpy as np
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from openai import AsyncOpenAI, OpenAI
from ragas.llms import llm_factory
from ragas.embeddings import OpenAIEmbeddings
from ragas.metrics.collections import (
    Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
)

# ── Paths and settings ────────────────────────────────────────────────────────

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from config_claude import get_openai_key

OPENAI_API_KEY  = get_openai_key()
QA_PATH         = ROOT / "data" / "qa_dataset.json"
CHROMA_DB_PATH  = ROOT / "chroma_db"
RETRIEVAL_PATH  = ROOT / "evaluation" / "results" / "results_retrieval.csv"
GENERATION_PATH = ROOT / "evaluation" / "results" / "results_generation.csv"

EMBEDDING_MODEL = "all-mpnet-base-v2"
LLM_MODEL       = "gpt-4o-mini"
K_RETRIEVE      = 5
K_VALUES        = [1, 3, 5]
COLLECTIONS     = ["supermarket_fixed", "supermarket_semantic"]

# ── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a virtual human guide for a supermarket. "
    "Answer the customer's question using only the information in the context. "
    "Be concise and accurate. If the answer is not in the context, say so."
)

RUBRIC_PROMPT = """\
You are evaluating a RAG system answer against a ground truth answer.

Question: {question}
Ground Truth: {ground_truth}
Generated Answer: {answer}
Context used: {context}

Score 0-3:
3 = Fully correct and complete
2 = Mostly correct, minor omission
1 = Partially correct, significant gap
0 = Wrong or hallucinated

Also check if the answer contains claims NOT supported by the context.

Respond ONLY in this JSON format:
{{"score": <0-3>, "hallucination": <true/false>, "reasoning": "<one sentence>"}}"""


# ── Retrieval functions ───────────────────────────────────────────────────────

def query_collection(collection, embedding_model, question):
    """
    Embed the question and retrieve top-K chunks from ChromaDB.
    Returns a flat list of dicts with metadata, document text, and similarity.
    """
    question_embedding = embedding_model.encode(
        question, convert_to_numpy=True
    ).tolist()

    raw = collection.query(
        query_embeddings=[question_embedding],
        n_results=K_RETRIEVE,
        include=["metadatas", "distances", "documents"],
    )

    results = []
    for i in range(len(raw["ids"][0])):
        results.append({
            "metadata":   raw["metadatas"][0][i],
            "document":   raw["documents"][0][i],
            "similarity": round(1 - raw["distances"][0][i], 4),
        })
    return results


def is_relevant(chunk, source_entity):
    """
    A chunk is relevant if the source entity appears in its header or text.
    Handles both canonical IDs (ZONE_02) and section refs (SECTION_8 → SECTION 8).
    """
    entity_normalised = source_entity.replace("_", " ")
    header = chunk["metadata"].get("entry_header", "")
    return (source_entity in header
            or entity_normalised in header
            or source_entity in chunk["document"])


def recall_at_k(chunks, source_entity, k):
    """1.0 if any of the top-k chunks is relevant, else 0.0."""
    for c in chunks[:k]:
        if is_relevant(c, source_entity):
            return 1.0
    return 0.0


def mrr_at_k(chunks, source_entity, k):
    """Reciprocal rank of the first relevant chunk in top-k, else 0.0."""
    for rank, chunk in enumerate(chunks[:k], start=1):
        if is_relevant(chunk, source_entity):
            return round(1.0 / rank, 4)
    return 0.0


# ── Generation functions ──────────────────────────────────────────────────────

def generate_answer(openai_client, question, chunk_texts):
    """Send the question and retrieved chunks to the LLM. Returns (answer, latency)."""
    context = "\n\n---\n\n".join(chunk_texts)
    t0 = time.perf_counter()
    response = openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0
    )
    return response.choices[0].message.content.strip(), time.perf_counter() - t0


def generate_without_context(openai_client, question):
    """
    Generate an answer using only the LLM's own knowledge — no retrieved context.
    Used for citation faithfulness: if this matches the context-grounded answer
    closely, the model was not genuinely using the retrieved chunks.
    Based on Wallat et al. (2025).
    """
    response = openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are a supermarket guide. Answer as best you can."},
            {"role": "user",   "content": question},
        ],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def judge_answer(openai_client, question, answer, ground_truth, context):
    """Ask the LLM to score the answer 0-3 and flag hallucinations."""
    response = openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": RUBRIC_PROMPT.format(
            question=question,
            ground_truth=ground_truth,
            answer=answer,
            context=context,
        )}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    try:
        result = json.loads(response.choices[0].message.content)
        return (
            int(result.get("score", 0)),
            bool(result.get("hallucination", False)),
            result.get("reasoning", ""),
        )
    except Exception:
        return 0, False, "parse error"


def citation_faithfulness(embedding_model, answer_with_context, answer_without_context):
    """
    Cosine similarity between the answer with and without context.
    Low = model genuinely used context. High = post-rationalisation.
    Based on Wallat et al. (2025).
    """
    emb_with    = embedding_model.encode(answer_with_context,    convert_to_numpy=True)
    emb_without = embedding_model.encode(answer_without_context, convert_to_numpy=True)
    similarity  = float(np.dot(emb_with, emb_without) /
                        (np.linalg.norm(emb_with) * np.linalg.norm(emb_without)))
    return round(similarity, 4)


def score_with_ragas(ragas_metrics, question, answer, chunk_texts, ground_truth):
    """
    Score one question-answer pair with four RAGAS metrics.
    RAGAS is async so we use asyncio.run() to call it from normal code.
    """
    async def run_all():
        results = {}
        try:
            r = await ragas_metrics["faithfulness"].ascore(
                user_input=question, response=answer, retrieved_contexts=chunk_texts)
            results["faithfulness"] = round(float(r.value), 4)
        except Exception:
            results["faithfulness"] = 0.0
        try:
            r = await ragas_metrics["answer_relevancy"].ascore(
                user_input=question, response=answer)
            results["answer_relevancy"] = round(float(r.value), 4)
        except Exception:
            results["answer_relevancy"] = 0.0
        try:
            r = await ragas_metrics["context_precision"].ascore(
                user_input=question, reference=ground_truth, retrieved_contexts=chunk_texts)
            results["context_precision"] = round(float(r.value), 4)
        except Exception:
            results["context_precision"] = 0.0
        try:
            r = await ragas_metrics["context_recall"].ascore(
                user_input=question, retrieved_contexts=chunk_texts, reference=ground_truth)
            results["context_recall"] = round(float(r.value), 4)
        except Exception:
            results["context_recall"] = 0.0
        return results

    return asyncio.run(run_all())


# ── Summary printers ──────────────────────────────────────────────────────────

def print_retrieval_summary(rows):
    print("\n" + "=" * 60)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 60)
    for method in ["fixed", "semantic"]:
        mr = [r for r in rows if r["method"] == method]
        n  = len(mr)
        print(f"\n{method.upper()} — {n} questions")
        for k in K_VALUES:
            recall = sum(r[f"recall@{k}"] for r in mr) / n
            mrr    = sum(r[f"mrr@{k}"]    for r in mr) / n
            print(f"  Recall@{k}: {recall:.4f}   MRR@{k}: {mrr:.4f}")
        lats = [r["latency_s"] for r in mr]
        print(f"  Top-1 similarity: {sum(r['top1_similarity'] for r in mr)/n:.4f}")
        print(f"  Latency: {statistics.mean(lats):.4f}s mean / {statistics.stdev(lats):.4f}s std")
        print("  Per-category Recall@5:")
        for cat in sorted(set(r["category"] for r in mr)):
            cr = [r for r in mr if r["category"] == cat]
            print(f"    {cat:<30} {sum(r['recall@5'] for r in cr)/len(cr):.4f}")
    print("=" * 60)


def print_generation_summary(rows):
    print("\n" + "=" * 60)
    print("GENERATION EVALUATION SUMMARY")
    print("=" * 60)
    metrics = ["rubric_score", "hallucination", "gen_latency_s",
               "citation_faithfulness", "faithfulness",
               "answer_relevancy", "context_precision", "context_recall"]
    for method in ["fixed", "semantic"]:
        mr = [r for r in rows if r["method"] == method]
        n  = len(mr)
        print(f"\n{method.upper()} — {n} questions")
        for m in metrics:
            print(f"  {m:<25} {sum(r[m] for r in mr)/n:.4f}")
        print("  Per-category rubric score:")
        for cat in sorted(set(r["category"] for r in mr)):
            cr = [r for r in mr if r["category"] == cat]
            print(f"    {cat:<30} {sum(r['rubric_score'] for r in cr)/len(cr):.4f}")
    print("=" * 60)


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    # Load questions
    questions = json.loads(QA_PATH.read_text(encoding="utf-8"))["questions"]
    print(f"Loaded {len(questions)} questions.")

    # Initialise shared components
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    openai_client   = OpenAI(api_key=OPENAI_API_KEY)
    chroma_client   = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))

    # RAGAS needs the async OpenAI client
    async_openai = AsyncOpenAI(api_key=OPENAI_API_KEY)
    ragas_llm    = llm_factory(model=LLM_MODEL, client=async_openai)
    ragas_emb    = OpenAIEmbeddings(client=async_openai)
    ragas_metrics = {
        "faithfulness":      Faithfulness(llm=ragas_llm),
        "answer_relevancy":  AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb),
        "context_precision": ContextPrecision(llm=ragas_llm),
        "context_recall":    ContextRecall(llm=ragas_llm),
    }

    RETRIEVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    retrieval_rows  = []
    generation_rows = []

    for collection_name in COLLECTIONS:
        method     = collection_name.split("_")[1]  # "fixed" or "semantic"
        collection = chroma_client.get_collection(collection_name)
        print(f"\n{'='*55}")
        print(f"Evaluating: {collection_name} ({collection.count()} chunks)")
        print(f"{'='*55}")

        for i, q in enumerate(questions, start=1):
            question     = q["question"]
            ground_truth = q["ground_truth_answer"]
            source_entity = q["source_entity"]
            category      = q["category"]

            # Step 1: retrieve — shared between retrieval and generation evaluation
            t0     = time.perf_counter()
            chunks = query_collection(collection, embedding_model, question)
            ret_latency = time.perf_counter() - t0

            chunk_texts = []
            for c in chunks:
                chunk_texts.append(c["document"])
            context     = "\n\n---\n\n".join(chunk_texts)

            # Step 2: retrieval metrics
            retrieval_rows.append({
                "question_id":     q["id"],
                "category":        category,
                "source_entity":   source_entity,
                "method":          method,
                "latency_s":       round(ret_latency, 6),
                "top1_similarity": chunks[0]["similarity"] if chunks else 0,
                "top1_chunk_id":   chunks[0]["metadata"]["chunk_id"] if chunks else "",
                "recall@1": recall_at_k(chunks, source_entity, 1),
                "recall@3": recall_at_k(chunks, source_entity, 3),
                "recall@5": recall_at_k(chunks, source_entity, 5),
                "mrr@1":    mrr_at_k(chunks, source_entity, 1),
                "mrr@3":    mrr_at_k(chunks, source_entity, 3),
                "mrr@5":    mrr_at_k(chunks, source_entity, 5),
            })

            # Step 3: generate answer with context
            answer, gen_latency = generate_answer(openai_client, question, chunk_texts)

            # Step 4: generate without context and compute citation faithfulness
            answer_no_context = generate_without_context(openai_client, question)
            cite_faith        = citation_faithfulness(embedding_model, answer, answer_no_context)

            # Step 5: judge the answer
            score, hallucination, reasoning = judge_answer(
                openai_client, question, answer, ground_truth, context
            )

            # Step 6: RAGAS
            ragas_scores = score_with_ragas(
                ragas_metrics, question, answer, chunk_texts, ground_truth
            )

            print(f"  [{i:3d}/150] {q['id']} | "
                  f"score={score} | hallucination={hallucination} | {gen_latency:.2f}s")

            generation_rows.append({
                "question_id":           q["id"],
                "category":              category,
                "method":                method,
                "answer":                answer,
                "rubric_score":          score,
                "hallucination":         int(hallucination),
                "gen_latency_s":         round(gen_latency, 4),
                "judge_reasoning":       reasoning,
                "citation_faithfulness": cite_faith,
                "faithfulness":          ragas_scores["faithfulness"],
                "answer_relevancy":      ragas_scores["answer_relevancy"],
                "context_precision":     ragas_scores["context_precision"],
                "context_recall":        ragas_scores["context_recall"],
            })

    # Save retrieval CSV
    retrieval_fieldnames = [
        "question_id", "category", "source_entity", "method",
        "latency_s", "top1_similarity", "top1_chunk_id",
        "recall@1", "recall@3", "recall@5",
        "mrr@1",    "mrr@3",    "mrr@5",
    ]
    with open(RETRIEVAL_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=retrieval_fieldnames)
        writer.writeheader()
        writer.writerows(retrieval_rows)
    print(f"\nSaved {len(retrieval_rows)} retrieval rows to {RETRIEVAL_PATH}")

    # Save generation CSV
    generation_fieldnames = [
        "question_id", "category", "method",
        "rubric_score", "hallucination", "gen_latency_s",
        "citation_faithfulness",
        "faithfulness", "answer_relevancy", "context_precision", "context_recall",
        "judge_reasoning", "answer",
    ]
    with open(GENERATION_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=generation_fieldnames)
        writer.writeheader()
        writer.writerows(generation_rows)
    print(f"Saved {len(generation_rows)} generation rows to {GENERATION_PATH}")

    # Print summaries
    print_retrieval_summary(retrieval_rows)
    print_generation_summary(generation_rows)


if __name__ == "__main__":
    run()