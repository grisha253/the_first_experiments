#!/usr/bin/env python3

import json
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


def main():
    root = Path(__file__).resolve().parent.parent
    db_path = root / "data" / "chroma_db"
    default_embedder = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    client = chromadb.PersistentClient(path=str(db_path), settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection("hse_faq")
    embedder_name = (collection.metadata or {}).get("embedder") or default_embedder
    model = SentenceTransformer(embedder_name)
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        emb = model.encode([q]).tolist()
        results = collection.query(
            query_embeddings=emb,
            n_results=3,
            include=["documents", "metadatas"],
        )
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        for i, (doc, meta) in enumerate(zip(docs, metas), 1):
            faq_id = (meta or {}).get("faq_id") or (results["ids"][0][i - 1].split("_chunk_")[0] if "_chunk_" in results["ids"][0][i - 1] else results["ids"][0][i - 1])
            print(f"  [{i}] ({faq_id}) {doc[:200]}{'...' if len(doc) > 200 else ''}")
        print()


if __name__ == "__main__":
    main()
