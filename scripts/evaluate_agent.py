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

from agent import run_agent
from lib.retrieval import (Config, _build_chunks, _dense_index, _dense_query, _rerank,
                            _collapse_to_faq_ids)
from lib.preprocess import preprocess
from lib.metrics import aggregate, hit_at_k, ndcg_at_k, reciprocal_rank


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def build_search_fn(docs, owners, cfg: Config):
    d_emb = _dense_index(docs, cfg)
    def search(q: str, k: int) -> list[tuple[str, str]]:
        q_pre = preprocess(q, cfg.preprocess_query)
        q_emb = _dense_query([q_pre], cfg)
        scores = (q_emb @ d_emb.T)[0]
        top_n = min(cfg.rerank_top_k, len(scores))
        top = np.argpartition(-scores, top_n - 1)[:top_n]
        top = top[np.argsort(-scores[top])]
        cand_docs = [docs[i] for i in top]
        cand_own = [owners[i] for i in top]
        if cfg.reranker:
            rs = _rerank(q_pre, cand_docs, cfg)
            order = np.argsort(-rs)
            cand_docs = [cand_docs[j] for j in order]
            cand_own = [cand_own[j] for j in order]
        return list(zip(cand_own[:k], cand_docs[:k]))
    return search


def metric_record(ranked: list[str], expected: str) -> dict:
    r = {"rr": reciprocal_rank(ranked, expected)}
    for k in (1, 3, 5, 10):
        r[f"hit@{k}"] = hit_at_k(ranked, expected, k)
        r[f"ndcg@{k}"] = ndcg_at_k(ranked, expected, k)
    return r


def vanilla_eval(query_items, search_fn) -> dict:
    per = []
    for q in query_items:
        hits = search_fn(q["question"], 10)
        ranked = [fid for fid, _ in hits]
        per.append(metric_record(ranked, q["id"]))
    return aggregate(per)


def agent_eval(query_items, search_fn, model: str, limit: int | None = None) -> dict:
    per = []
    extras = []
    items = query_items[:limit] if limit else query_items
    for i, q in enumerate(items, 1):
        t0 = time.time()
        res = run_agent(q["question"], search_fn, model=model, top_k=5)
        dt = time.time() - t0
        ranked = res.retrieved_faq_ids
        rec = metric_record(ranked, q["id"])
        per.append(rec)
        extras.append({"qid": i, "expected": q["id"], "iters": res.iterations,
                       "tool_calls": len(res.tool_calls), "seconds": round(dt, 2),
                       "ranked": ranked[:10], "answer_preview": (res.answer or "")[:120]})
        if i % 10 == 0:
            print(f"  agent: {i}/{len(items)} done")
    agg = aggregate(per)
    agg["avg_iters"] = round(sum(e["iters"] for e in extras) / max(len(extras), 1), 2)
    agg["avg_tool_calls"] = round(sum(e["tool_calls"] for e in extras) / max(len(extras), 1), 2)
    agg["avg_seconds"] = round(sum(e["seconds"] for e in extras) / max(len(extras), 1), 2)
    return agg, extras


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5:7b-instruct")
    p.add_argument("--limit", type=int, default=None,
                   help="ограничить число запросов (для отладки)")
    p.add_argument("--no-rerank", action="store_true")
    args = p.parse_args()

    faq = json.loads((ROOT / "data" / "faq.json").read_text(encoding="utf-8"))
    paras = json.loads((ROOT / "data" / "validation_paraphrases.json").read_text(encoding="utf-8"))
    by_id = {it["id"]: it for it in faq}
    para_q = []
    for entry in paras:
        b = by_id.get(entry["id"])
        if not b: continue
        for x in entry.get("paraphrases", []):
            para_q.append({"id": b["id"], "question": x, "answer": b["answer"]})

    cfg = Config(embedder="intfloat/multilingual-e5-base",
                 reranker=None if args.no_rerank else "BAAI/bge-reranker-v2-m3",
                 rerank_top_k=20)
    docs, owners = _build_chunks(faq, cfg)
    search_fn = build_search_fn(docs, owners, cfg)

    rows = []

    print("\n=== vanilla on ORIGINAL ===")
    m = vanilla_eval(faq if args.limit is None else faq[:args.limit], search_fn)
    print(json.dumps(m, ensure_ascii=False)); rows.append({"system": "vanilla", "dataset": "original", **m})

    print("\n=== vanilla on PARAPHRASES ===")
    m = vanilla_eval(para_q if args.limit is None else para_q[:args.limit], search_fn)
    print(json.dumps(m, ensure_ascii=False)); rows.append({"system": "vanilla", "dataset": "paraphrases", **m})

    print("\n=== agent on ORIGINAL ===")
    m, ex = agent_eval(faq, search_fn, args.model, args.limit)
    print(json.dumps(m, ensure_ascii=False)); rows.append({"system": "agent", "dataset": "original", **m})
    (RESULTS / "agent_orig_trace.json").write_text(json.dumps(ex, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")

    print("\n=== agent on PARAPHRASES ===")
    m, ex = agent_eval(para_q, search_fn, args.model, args.limit)
    print(json.dumps(m, ensure_ascii=False)); rows.append({"system": "agent", "dataset": "paraphrases", **m})
    (RESULTS / "agent_para_trace.json").write_text(json.dumps(ex, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "agent_vs_vanilla.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows:
        keys = list({k for r in rows for k in r.keys()})
        keys = ["system", "dataset"] + [k for k in keys if k not in ("system", "dataset")]
        with (RESULTS / "agent_vs_vanilla.csv").open("w", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r)
    print("\nsaved: results/agent_vs_vanilla.{csv,json}")


if __name__ == "__main__":
    main()
