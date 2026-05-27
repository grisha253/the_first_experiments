#!/usr/bin/env python3
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from lib.retrieval import (Config, _bm25_index, _bm25_scores, _build_chunks,
                            _collapse_to_faq_ids, _dense_index, _dense_query, _rerank)
from lib.preprocess import preprocess
from lib.metrics import aggregate, hit_at_k, ndcg_at_k, reciprocal_rank


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def eval_queries(docs, owners, query_items, cfg):
    queries = [preprocess(q["question"], cfg.preprocess_query) for q in query_items]
    expected = [q["id"] for q in query_items]
    if cfg.retriever == "dense":
        d = _dense_index(docs, cfg)
        q = _dense_query(queries, cfg)
        scores = q @ d.T
    elif cfg.retriever == "bm25":
        bm = _bm25_index(docs)
        scores = np.stack([_bm25_scores(bm, x) for x in queries])
    else:
        d = _dense_index(docs, cfg)
        q = _dense_query(queries, cfg)
        bm = _bm25_index(docs)
        dense = q @ d.T
        sparse = np.stack([_bm25_scores(bm, x) for x in queries])
        def nz(x):
            mn = x.min(axis=1, keepdims=True); mx = x.max(axis=1, keepdims=True)
            return (x - mn) / np.maximum(mx - mn, 1e-9)
        scores = 0.5 * nz(dense) + 0.5 * nz(sparse)

    per_q = []
    for qi, (qt, exp) in enumerate(zip(queries, expected)):
        row = scores[qi]
        top_n = min(cfg.rerank_top_k, len(row))
        top = np.argpartition(-row, top_n - 1)[:top_n]
        top = top[np.argsort(-row[top])]
        scored = [(float(row[i]), owners[i]) for i in top]
        if cfg.reranker:
            cand_docs = [docs[i] for i in top]
            rs = _rerank(qt, cand_docs, cfg)
            order = np.argsort(-rs)
            scored = [(float(rs[j]), owners[top[j]]) for j in order]
        ranked = _collapse_to_faq_ids(scored, max(cfg.top_k_eval))
        r = {"hit@1": hit_at_k(ranked, exp, 1), "hit@3": hit_at_k(ranked, exp, 3),
             "hit@5": hit_at_k(ranked, exp, 5), "hit@10": hit_at_k(ranked, exp, 10),
             "ndcg@1": ndcg_at_k(ranked, exp, 1), "ndcg@3": ndcg_at_k(ranked, exp, 3),
             "ndcg@5": ndcg_at_k(ranked, exp, 5), "ndcg@10": ndcg_at_k(ranked, exp, 10),
             "rr": reciprocal_rank(ranked, exp)}
        per_q.append(r)
    return aggregate(per_q, cfg.top_k_eval)


def main():
    faq = json.loads((ROOT / "data" / "faq.json").read_text(encoding="utf-8"))
    paras = json.loads((ROOT / "data" / "validation_paraphrases.json").read_text(encoding="utf-8"))
    by_id = {it["id"]: it for it in faq}
    para_queries = []
    for entry in paras:
        base = by_id.get(entry["id"])
        if not base:
            continue
        for p in entry.get("paraphrases", []):
            para_queries.append({"id": base["id"], "question": p, "answer": base["answer"]})

    configs = [
        ("BM25", Config(retriever="bm25", label="bm25")),
        ("BM25 + lemma", Config(retriever="bm25", preprocess_doc="lemmatize",
                                 preprocess_query="lemmatize", label="bm25+lemma")),
        ("MiniLM", Config(embedder="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                          label="minilm")),
        ("mpnet", Config(embedder="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
                         label="mpnet")),
        ("e5-base", Config(embedder="intfloat/multilingual-e5-base", label="e5")),
        ("e5-base + bge-rerank", Config(embedder="intfloat/multilingual-e5-base",
                                         reranker="BAAI/bge-reranker-v2-m3",
                                         rerank_top_k=20, label="e5+bge")),
        ("Hybrid e5+BM25", Config(embedder="intfloat/multilingual-e5-base",
                                   retriever="hybrid",
                                   preprocess_doc="lemmatize", preprocess_query="lemmatize",
                                   label="hybrid")),
    ]

    rows = []
    for name, cfg in configs:
        print(f"\n=== {name} ===")
        docs, owners = _build_chunks(faq, cfg)
        t0 = time.time()
        m_orig = eval_queries(docs, owners, faq, cfg)
        m_para = eval_queries(docs, owners, para_queries, cfg)
        dt = time.time() - t0
        row = {"config": name,
               "orig_Hit@1": m_orig["Hit@1"], "orig_Hit@3": m_orig["Hit@3"],
               "orig_Hit@5": m_orig["Hit@5"], "orig_MRR": m_orig["MRR"],
               "para_Hit@1": m_para["Hit@1"], "para_Hit@3": m_para["Hit@3"],
               "para_Hit@5": m_para["Hit@5"], "para_MRR": m_para["MRR"],
               "delta_Hit@1": round(m_orig["Hit@1"] - m_para["Hit@1"], 4),
               "delta_MRR": round(m_orig["MRR"] - m_para["MRR"], 4),
               "seconds": round(dt, 1)}
        rows.append(row)
        print(f"  orig: Hit@1={m_orig['Hit@1']} MRR={m_orig['MRR']}")
        print(f"  para: Hit@1={m_para['Hit@1']} MRR={m_para['MRR']}  "
              f"(Δ Hit@1={row['delta_Hit@1']:.3f}, Δ MRR={row['delta_MRR']:.3f}, {dt:.1f}s)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "paraphrase_grid.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (RESULTS / "paraphrase_grid.csv").open("w", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nsaved: results/paraphrase_grid.{{csv,json}}")


if __name__ == "__main__":
    main()
