#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder", type=str, default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--faq", type=Path, default=None)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("-o", "--output", type=Path, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    faq_path = args.faq or root / "data" / "faq.json"
    db_path = args.db or root / "data" / "chroma_db"
    out_path = args.output or root / "data" / "retrieval_metrics.json"

    faq = json.loads(faq_path.read_text(encoding="utf-8"))
    if not faq:
        raise SystemExit("empty")

    model = SentenceTransformer(args.embedder)
    client = chromadb.PersistentClient(path=str(db_path), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection("hse_faq")

    questions = [item["question"] for item in faq]
    expected_ids = [item["id"] for item in faq]

    query_embeddings = model.encode(questions, show_progress_bar=True).tolist()

    k_values = [1, 3, 5, 10]
    hits = {k: 0 for k in k_values}
    reciprocal_ranks = []

    for q_emb, expected_id in zip(query_embeddings, expected_ids):
        results = collection.query(query_embeddings=[q_emb], n_results=max(k_values), include=["metadatas"])
        retrieved_metadatas = results["metadatas"][0]
        retrieved_ids = results["ids"][0]
        faq_ids = []
        for mid, doc_id in zip(retrieved_metadatas, retrieved_ids):
            if mid and "faq_id" in mid:
                faq_ids.append(mid["faq_id"])
            else:
                faq_ids.append(doc_id.split("_chunk_")[0] if "_chunk_" in doc_id else doc_id)

        for k in k_values:
            if expected_id in faq_ids[:k]:
                hits[k] += 1

        try:
            rank = faq_ids.index(expected_id) + 1
            reciprocal_ranks.append(1.0 / rank)
        except ValueError:
            reciprocal_ranks.append(0.0)

    n = len(faq)
    mrr = sum(reciprocal_ranks) / n if n else 0.0

    report = {
        "n_queries": n,
        "embedder": args.embedder,
        "hit_at_k": {f"Hit@{k}": round(hits[k] / n, 4) for k in k_values},
        "MRR": round(mrr, 4)
    }

    print("--- retrieval metrics ---")
    print(f"queries: {n}")
    for k in k_values:
        print(f"Hit@{k}: {hits[k]/n:.2%} ({hits[k]}/{n})")
    print(f"MRR: {mrr:.4f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
