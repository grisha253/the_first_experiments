#!/usr/bin/env python3
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.llm import chat
from lib.retrieval import (Config, _build_chunks, _dense_index, _dense_query,
                            _rerank)
from lib.preprocess import preprocess

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

SYSTEM = """Ты — помощник приёмной комиссии ВШЭ для абитуриентов.
Отвечай на вопрос ТОЛЬКО на основе приведённых фрагментов FAQ. Не добавляй информацию из своих знаний.
Если в фрагментах нет ответа на вопрос — скажи: "Я не нашёл ответа в базе, переформулируйте вопрос или обратитесь в приёмную комиссию".
Отвечай кратко (1-3 предложения) и по-русски."""

USER_TMPL = """Вопрос: {q}

Фрагменты из FAQ (могут быть нерелевантными):
{ctx}

Дай ответ строго по фрагментам."""


def build_search(faq, cfg):
    docs, owners = _build_chunks(faq, cfg)
    doc_emb = _dense_index(docs, cfg)

    def search(query: str, k: int = 3):
        qp = preprocess(query, cfg.preprocess_query)
        qe = _dense_query([qp], cfg)
        scores = (qe @ doc_emb.T)[0]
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


def main():
    print("Загружаю FAQ и индекс…")
    faq = json.loads((ROOT / "data" / "faq.json").read_text(encoding="utf-8"))
    cfg = Config(
        embedder="intfloat/multilingual-e5-base",
        reranker="BAAI/bge-reranker-v2-m3",
        rerank_top_k=20,
    )
    search = build_search(faq, cfg)
    print(f"Готов. FAQ из {len(faq)} записей, e5-base + bge-reranker + qwen2.5:7b-instruct.")
    print("Задавай вопрос (пустая строка или Ctrl+C — выход).\n")

    while True:
        try:
            q = input("Вопрос: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            break

        t0 = time.time()
        hits = search(q, k=3)
        t_retrieve = time.time() - t0

        ctx = "\n\n".join(f"[{fid}] {snip}" for fid, snip in hits) or "(пусто)"
        try:
            t1 = time.time()
            ans = chat(
                [{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": USER_TMPL.format(q=q, ctx=ctx)}],
                model="qwen2.5:7b-instruct",
                temperature=0.1,
                num_predict=300,
            )
            t_gen = time.time() - t1
        except Exception as e:
            print(f"  Ошибка LLM: {e}")
            continue

        print(f"\n  Найденные FAQ: {[fid for fid, _ in hits]}")
        print(f"  Латентность: retrieve {t_retrieve:.1f}s + generate {t_gen:.1f}s = {t_retrieve+t_gen:.1f}s")
        print(f"\n  Ответ: {ans}\n")


if __name__ == "__main__":
    main()
