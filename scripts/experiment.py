#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from lib.retrieval import Config, run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preprocess-doc", default="raw")
    p.add_argument("--preprocess-query", default="raw")
    p.add_argument("--no-question", action="store_true")
    p.add_argument("--chunking", default="full", choices=["full", "fixed", "recursive", "sentence"])
    p.add_argument("--chunk-size", type=int, default=None)
    p.add_argument("--overlap", type=int, default=0)
    p.add_argument("--n-sentences", type=int, default=2)
    p.add_argument("--retriever", default="dense", choices=["dense", "bm25", "hybrid"])
    p.add_argument("--embedder", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    p.add_argument("--reranker", default=None)
    p.add_argument("--rerank-top-k", type=int, default=20)
    p.add_argument("--faq", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--label", default="")
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    faq_path = args.faq or root / "data" / "faq.json"
    faq = json.loads(faq_path.read_text(encoding="utf-8"))

    cfg = Config(
        preprocess_doc=args.preprocess_doc,
        preprocess_query=args.preprocess_query,
        include_question=not args.no_question,
        chunking_method=args.chunking,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        n_sentences=args.n_sentences,
        retriever=args.retriever,
        embedder=args.embedder,
        reranker=args.reranker,
        rerank_top_k=args.rerank_top_k,
        label=args.label,
    )
    result = run(faq, cfg)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(f"chunks: {result['n_chunks']}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        slim = {k: v for k, v in result.items() if k != "per_query"}
        args.output.write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
