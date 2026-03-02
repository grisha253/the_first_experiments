import argparse
import json
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


def chunk_text(text: str, chunk_size: int | None, overlap: int = 0) -> list[str]:
    if not text.strip():
        return [""]
    if chunk_size is None or chunk_size >= len(text):
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--embedder", type=str, default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--faq", type=Path, default=None)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--no-question", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    faq_path = args.faq or root / "data" / "faq.json"
    db_path = args.db or root / "data" / "chroma_db"

    faq = json.loads(faq_path.read_text(encoding="utf-8"))
    if not faq:
        raise SystemExit("empty")

    ids = []
    documents = []
    metadatas = []

    for item in faq:
        faq_id = item["id"]
        text = (item["question"] + "\n\n" + item["answer"]) if not args.no_question else item["answer"]
        chunks = chunk_text(text, args.chunk_size, args.overlap)
        for i, chunk in enumerate(chunks):
            if not chunk.strip():
                continue
            ids.append(f"{faq_id}_chunk_{i}" if len(chunks) > 1 else faq_id)
            documents.append(chunk)
            metadatas.append({"faq_id": faq_id, "chunk_idx": i})

    model = SentenceTransformer(args.embedder)
    embeddings = model.encode(documents, show_progress_bar=True).tolist()

    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path), settings=Settings(anonymized_telemetry=False))
    try:
        client.delete_collection("hse_faq")
    except Exception:
        pass
    collection = client.create_collection(name="hse_faq", metadata={"embedder": args.embedder})
    collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
    print(f"indexed {len(ids)} chunks")


if __name__ == "__main__":
    main()
