#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from lib.retrieval import Config, run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--embedder", default="intfloat/multilingual-e5-base")
    p.add_argument("--reranker", default=None)
    p.add_argument("--retriever", default="dense", choices=["dense", "bm25", "hybrid"])
    p.add_argument("--preprocess-doc", default="raw")
    p.add_argument("--preprocess-query", default="raw")
    p.add_argument("--include-question", action="store_true", default=True)
    p.add_argument("--no-question", dest="include_question", action="store_false")
    p.add_argument("--chunking", default="full")
    p.add_argument("--chunk-size", type=int, default=None)
    p.add_argument("--n-sentences", type=int, default=2)
    p.add_argument("--label", default="paraphrase-eval")
    p.add_argument("--faq", type=Path, default=None)
    p.add_argument("--paraphrases", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    faq_path = args.faq or root / "data" / "faq.json"
    para_path = args.paraphrases or root / "data" / "validation_paraphrases.json"

    faq = json.loads(faq_path.read_text(encoding="utf-8"))
    paraphrases = json.loads(para_path.read_text(encoding="utf-8"))

    by_id = {it["id"]: it for it in faq}
    aug_faq_original = []
    aug_faq_paraphrased = []
    for entry in paraphrases:
        base = by_id.get(entry["id"])
        if not base:
            continue
        aug_faq_original.append(base)
        for p in entry.get("paraphrases", []):
            aug_faq_paraphrased.append({
                "id": base["id"],
                "question": p,
                "answer": base["answer"],
            })

    cfg = Config(
        preprocess_doc=args.preprocess_doc,
        preprocess_query=args.preprocess_query,
        include_question=args.include_question,
        chunking_method=args.chunking,
        chunk_size=args.chunk_size,
        n_sentences=args.n_sentences,
        retriever=args.retriever,
        embedder=args.embedder,
        reranker=args.reranker,
        label=args.label,
    )

    print(f"\n--- ORIGINAL questions ({len(aug_faq_original)}) ---")
    res_orig = run(aug_faq_original, cfg)
    print(json.dumps(res_orig["metrics"], ensure_ascii=False, indent=2))

    print(f"\n--- PARAPHRASES ({len(aug_faq_paraphrased)}) ---")
    from lib.retrieval import _build_chunks, _dense_index, _dense_query, _bm25_index, _bm25_scores, _rerank, _collapse_to_faq_ids
    from lib.preprocess import preprocess
    import numpy as np

    docs, owners = _build_chunks(aug_faq_original, cfg)
    queries = [preprocess(q["question"], cfg.preprocess_query) for q in aug_faq_paraphrased]
    expected = [q["id"] for q in aug_faq_paraphrased]

    if cfg.retriever == "dense":
        d_emb = _dense_index(docs, cfg)
        q_emb = _dense_query(queries, cfg)
        scores = q_emb @ d_emb.T
    elif cfg.retriever == "bm25":
        bm25 = _bm25_index(docs)
        scores = np.stack([_bm25_scores(bm25, q) for q in queries])
    else:
        d_emb = _dense_index(docs, cfg)
        q_emb = _dense_query(queries, cfg)
        dense = q_emb @ d_emb.T
        bm25 = _bm25_index(docs)
        sparse = np.stack([_bm25_scores(bm25, q) for q in queries])
        def nz(x):
            mn = x.min(axis=1, keepdims=True); mx = x.max(axis=1, keepdims=True)
            return (x - mn) / np.maximum(mx - mn, 1e-9)
        scores = 0.5 * nz(dense) + 0.5 * nz(sparse)

    from lib.metrics import hit_at_k, ndcg_at_k, reciprocal_rank, aggregate
    per_q = []
    for qi, (qt, exp) in enumerate(zip(queries, expected)):
        row = scores[qi]
        top = np.argpartition(-row, min(cfg.rerank_top_k, len(row) - 1))[:cfg.rerank_top_k]
        top = top[np.argsort(-row[top])]
        scored = [(float(row[i]), owners[i]) for i in top]
        if cfg.reranker:
            cand_docs = [docs[i] for i in top]
            cand_own = [owners[i] for i in top]
            rs = _rerank(qt, cand_docs, cfg)
            order = np.argsort(-rs)
            scored = [(float(rs[j]), cand_own[j]) for j in order]
        ranked = _collapse_to_faq_ids(scored, max(cfg.top_k_eval))
        r = {"qid": qi, "expected": exp, "query": qt[:80], "ranked": ranked}
        for k in cfg.top_k_eval:
            r[f"hit@{k}"] = hit_at_k(ranked, exp, k)
            r[f"ndcg@{k}"] = ndcg_at_k(ranked, exp, k)
        r["rr"] = reciprocal_rank(ranked, exp)
        per_q.append(r)
    res_para = {"metrics": aggregate(per_q, cfg.top_k_eval), "per_query": per_q}
    print(json.dumps(res_para["metrics"], ensure_ascii=False, indent=2))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "config": cfg.__dict__,
            "original": res_orig["metrics"],
            "paraphrased": res_para["metrics"],
            "per_paraphrase": per_q,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
