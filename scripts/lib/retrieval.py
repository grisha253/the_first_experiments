from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from .chunking import chunk
from .metrics import aggregate, hit_at_k, ndcg_at_k, reciprocal_rank
from .preprocess import preprocess


@dataclass
class Config:
    preprocess_doc: str = "raw"
    preprocess_query: str = "raw"
    include_question: bool = True
    chunking_method: str = "full"
    chunk_size: int | None = None
    overlap: int = 0
    n_sentences: int = 2
    retriever: str = "dense"
    embedder: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    reranker: str | None = None
    rerank_top_k: int = 20
    top_k_eval: tuple[int, ...] = (1, 3, 5, 10)
    label: str = ""
    extras: dict = field(default_factory=dict)


@lru_cache(maxsize=8)
def _load_embedder(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


@lru_cache(maxsize=4)
def _load_cross_encoder(name: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(name)


def _build_chunks(faq: list[dict], cfg: Config) -> tuple[list[str], list[str]]:
    docs, owners = [], []
    chunk_params: dict[str, Any] = {}
    if cfg.chunking_method == "fixed":
        chunk_params = {"size": cfg.chunk_size, "overlap": cfg.overlap}
    elif cfg.chunking_method == "recursive":
        chunk_params = {"size": cfg.chunk_size, "overlap": cfg.overlap}
    elif cfg.chunking_method == "sentence":
        chunk_params = {"n": cfg.n_sentences}

    for item in faq:
        text = (item["question"] + "\n\n" + item["answer"]) if cfg.include_question else item["answer"]
        text = preprocess(text, cfg.preprocess_doc)
        parts = chunk(text, cfg.chunking_method, **chunk_params)
        for p in parts:
            if not p or not p.strip():
                continue
            docs.append(p)
            owners.append(item["id"])
    return docs, owners


def _dense_index(docs: list[str], cfg: Config) -> np.ndarray:
    model = _load_embedder(cfg.embedder)
    is_e5 = "e5" in cfg.embedder.lower()
    texts = [("passage: " + d) if is_e5 else d for d in docs]
    emb = model.encode(texts, show_progress_bar=False, normalize_embeddings=True, batch_size=64)
    return np.asarray(emb, dtype=np.float32)


def _dense_query(queries: list[str], cfg: Config) -> np.ndarray:
    model = _load_embedder(cfg.embedder)
    is_e5 = "e5" in cfg.embedder.lower()
    texts = [("query: " + q) if is_e5 else q for q in queries]
    emb = model.encode(texts, show_progress_bar=False, normalize_embeddings=True, batch_size=64)
    return np.asarray(emb, dtype=np.float32)


def _bm25_index(docs: list[str]):
    from rank_bm25 import BM25Okapi
    tokenized = [d.split() for d in docs]
    return BM25Okapi(tokenized)


def _bm25_scores(bm25, query: str) -> np.ndarray:
    return np.asarray(bm25.get_scores(query.split()), dtype=np.float32)


def _rerank(query: str, candidates: list[str], cfg: Config) -> np.ndarray:
    ce = _load_cross_encoder(cfg.reranker)
    pairs = [(query, c) for c in candidates]
    return np.asarray(ce.predict(pairs), dtype=np.float32)


def _collapse_to_faq_ids(scored: list[tuple[float, str]], k_max: int) -> list[str]:
    best: dict[str, float] = {}
    for s, fid in scored:
        if fid not in best or s > best[fid]:
            best[fid] = s
    ordered = sorted(best.items(), key=lambda x: -x[1])
    return [fid for fid, _ in ordered[:k_max]]


def run(faq: list[dict], cfg: Config) -> dict:
    docs, owners = _build_chunks(faq, cfg)
    queries = [preprocess(item["question"], cfg.preprocess_query) for item in faq]
    expected = [item["id"] for item in faq]

    if cfg.retriever == "dense":
        doc_emb = _dense_index(docs, cfg)
        q_emb = _dense_query(queries, cfg)
        scores = q_emb @ doc_emb.T
    elif cfg.retriever == "bm25":
        bm25 = _bm25_index(docs)
        scores = np.stack([_bm25_scores(bm25, q) for q in queries])
    elif cfg.retriever == "hybrid":
        doc_emb = _dense_index(docs, cfg)
        q_emb = _dense_query(queries, cfg)
        dense = q_emb @ doc_emb.T
        bm25 = _bm25_index(docs)
        sparse = np.stack([_bm25_scores(bm25, q) for q in queries])
        def norm(x):
            mn = x.min(axis=1, keepdims=True)
            mx = x.max(axis=1, keepdims=True)
            return (x - mn) / np.maximum(mx - mn, 1e-9)
        scores = 0.5 * norm(dense) + 0.5 * norm(sparse)
    else:
        raise ValueError(cfg.retriever)

    k_max = max(cfg.top_k_eval)
    per_query = []
    for qi, (q_text_raw, exp_id) in enumerate(zip(queries, expected)):
        row = scores[qi]
        top_idx = np.argpartition(-row, min(cfg.rerank_top_k, len(row) - 1))[: cfg.rerank_top_k]
        top_idx = top_idx[np.argsort(-row[top_idx])]
        scored = [(float(row[i]), owners[i]) for i in top_idx]
        cand_docs_text = [docs[i] for i in top_idx]
        cand_faq = [owners[i] for i in top_idx]

        if cfg.reranker:
            rerank_scores = _rerank(q_text_raw, cand_docs_text, cfg)
            order = np.argsort(-rerank_scores)
            scored = [(float(rerank_scores[j]), cand_faq[j]) for j in order]

        ranked_faq = _collapse_to_faq_ids(scored, k_max)
        rec = {"qid": qi, "expected": exp_id, "ranked": ranked_faq}
        for k in cfg.top_k_eval:
            rec[f"hit@{k}"] = hit_at_k(ranked_faq, exp_id, k)
            rec[f"ndcg@{k}"] = ndcg_at_k(ranked_faq, exp_id, k)
        rec["rr"] = reciprocal_rank(ranked_faq, exp_id)
        per_query.append(rec)

    agg = aggregate(per_query, cfg.top_k_eval)
    return {
        "config": cfg.__dict__,
        "n_chunks": len(docs),
        "metrics": agg,
        "per_query": per_query,
    }
