#!/usr/bin/env python3
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from lib.llm import chat
from lib.retrieval import (Config, _build_chunks, _dense_index, _dense_query,
                            _collapse_to_faq_ids, _rerank)
from lib.preprocess import preprocess


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

SYSTEM = """Ты — помощник приёмной комиссии ВШЭ для абитуриентов.
Отвечай на вопрос ТОЛЬКО на основе приведённых фрагментов FAQ. Не добавляй информацию из своих знаний.
Если в фрагментах нет ответа на вопрос — скажи: "Я не нашёл ответа в базе, переформулируйте вопрос или обратитесь в приёмную комиссию".
Отвечай кратко (1-3 предложения) и по-русски."""

USER_TMPL = """Вопрос: {q}

Фрагменты из FAQ (могут быть нерелевантными):
{ctx}

Дай ответ строго по фрагментам."""


def build_search_fn(docs, owners, cfg: Config):
    d = _dense_index(docs, cfg)
    def search(q: str, k: int):
        qp = preprocess(q, cfg.preprocess_query)
        qe = _dense_query([qp], cfg)
        scores = (qe @ d.T)[0]
        top_n = min(cfg.rerank_top_k, len(scores))
        top = np.argpartition(-scores, top_n - 1)[:top_n]
        top = top[np.argsort(-scores[top])]
        cand_docs = [docs[i] for i in top]
        cand_own = [owners[i] for i in top]
        if cfg.reranker:
            rs = _rerank(qp, cand_docs, cfg)
            order = np.argsort(-rs)
            cand_docs = [cand_docs[j] for j in order]
            cand_own = [cand_own[j] for j in order]
        return list(zip(cand_own[:k], cand_docs[:k]))
    return search


def generate_one(question: str, ctx_chunks: list[tuple[str, str]], model: str,
                 no_context: bool) -> str:
    if no_context:
        return chat([{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": f"Вопрос: {question}\n\n(фрагментов нет — отвечай только если уверен; иначе скажи что не знаешь)"}],
                    model=model, temperature=0.1, num_predict=300)
    ctx_text = "\n\n".join(f"[{fid}] {snip}" for fid, snip in ctx_chunks) or "(пусто)"
    return chat([{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": USER_TMPL.format(q=question, ctx=ctx_text)}],
                model=model, temperature=0.1, num_predict=300)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5:7b-instruct")
    p.add_argument("--embedder", default="intfloat/multilingual-e5-base")
    p.add_argument("--reranker", default=None)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--use-paraphrases", action="store_true")
    p.add_argument("--no-context", action="store_true",
                   help="не передавать retrieved chunks в LLM (baseline без RAG)")
    p.add_argument("--label", required=True)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    faq = json.loads((ROOT / "data" / "faq.json").read_text(encoding="utf-8"))
    by_id = {it["id"]: it for it in faq}

    if args.use_paraphrases:
        paras = json.loads((ROOT / "data" / "validation_paraphrases.json").read_text(encoding="utf-8"))
        items = []
        for e in paras:
            b = by_id.get(e["id"])
            if not b: continue
            for x in e.get("paraphrases", []):
                items.append({"id": b["id"], "question": x, "answer": b["answer"]})
    else:
        items = faq

    items = items[: args.limit] if args.limit else items

    cfg = Config(embedder=args.embedder, reranker=args.reranker, rerank_top_k=20)
    docs, owners = _build_chunks(faq, cfg)
    search = build_search_fn(docs, owners, cfg) if not args.no_context else None

    out_rows = []
    for i, q in enumerate(items, 1):
        t0 = time.time()
        retrieved = [] if args.no_context else search(q["question"], args.top_k)
        try:
            ans = generate_one(q["question"], retrieved, args.model, args.no_context)
        except Exception as e:
            ans = f"(generation error: {e})"
        dt = time.time() - t0
        out_rows.append({
            "qid": i,
            "expected_id": q["id"],
            "question": q["question"],
            "ground_truth": q["answer"],
            "retrieved": [{"faq_id": fid, "snippet": snip[:500]} for fid, snip in retrieved],
            "generated": ans,
            "seconds": round(dt, 2),
        })
        if i % 5 == 0:
            print(f"  {i}/{len(items)} done")

    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = args.output or RESULTS / f"generation_{args.label}.json"
    out_path.write_text(json.dumps({
        "label": args.label,
        "model": args.model,
        "embedder": args.embedder,
        "reranker": args.reranker,
        "top_k": args.top_k,
        "use_paraphrases": args.use_paraphrases,
        "no_context": args.no_context,
        "rows": out_rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
