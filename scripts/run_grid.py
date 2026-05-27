#!/usr/bin/env python3
import argparse
import csv
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(Path.home() / ".cache" / "huggingface" / "hub"))
warnings.filterwarnings("ignore")

from lib.retrieval import Config, run


ROOT = Path(__file__).resolve().parent.parent
FAQ_PATH = ROOT / "data" / "faq.json"
RESULTS = ROOT / "results"


def load_faq():
    return json.loads(FAQ_PATH.read_text(encoding="utf-8"))


def save_grid(rows: list[dict], name: str):
    RESULTS.mkdir(parents=True, exist_ok=True)
    j = RESULTS / f"{name}.json"
    c = RESULTS / f"{name}.csv"
    j.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows:
        keys = list(rows[0].keys())
        with c.open("w", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r)
    print(f"saved: {j.name}, {c.name}")


def run_one(faq, cfg: Config, extra: dict | None = None) -> dict:
    t0 = time.time()
    res = run(faq, cfg)
    dt = time.time() - t0
    row = {"label": cfg.label, **(extra or {}), **res["metrics"],
           "n_chunks": res["n_chunks"], "seconds": round(dt, 1)}
    print(f"  {cfg.label}: Hit@1={row['Hit@1']} Hit@3={row['Hit@3']} "
          f"Hit@5={row['Hit@5']} MRR={row['MRR']} ({dt:.1f}s, {row['n_chunks']} chunks)")
    return row


def grid_preprocess(faq) -> list[dict]:
    strategies = ["raw", "lowercase", "normalize", "no_stopwords", "lemmatize"]
    rows = []
    print("\n== preprocess (dense, symmetric) ==")
    for s in strategies:
        cfg = Config(preprocess_doc=s, preprocess_query=s, label=f"dense:{s}")
        rows.append(run_one(faq, cfg, {"retriever": "dense", "strategy": s}))
    print("\n== preprocess (BM25, symmetric) ==")
    for s in strategies:
        cfg = Config(preprocess_doc=s, preprocess_query=s, retriever="bm25",
                     label=f"bm25:{s}")
        rows.append(run_one(faq, cfg, {"retriever": "bm25", "strategy": s}))
    return rows


def grid_chunking(faq) -> list[dict]:
    rows = []
    configs: list[tuple[str, Config]] = []
    configs.append(("full", Config(chunking_method="full", label="full")))
    for size in (256, 512, 1024):
        for ov in (0, 50, 100):
            configs.append((f"fixed_{size}_o{ov}",
                            Config(chunking_method="fixed", chunk_size=size, overlap=ov,
                                   label=f"fixed_{size}_o{ov}")))
    for size in (256, 512, 1024):
        configs.append((f"rec_{size}",
                        Config(chunking_method="recursive", chunk_size=size, overlap=50,
                               label=f"recursive_{size}_o50")))
    for n in (1, 2, 3):
        configs.append((f"sent_{n}",
                        Config(chunking_method="sentence", n_sentences=n,
                               label=f"sentence_{n}")))
    print("\n== chunking ==")
    for tag, cfg in configs:
        rows.append(run_one(faq, cfg, {"chunking": tag}))
    return rows


def grid_embedders(faq, light: bool = False) -> list[dict]:
    light_models = [
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        "intfloat/multilingual-e5-base",
    ]
    heavy_models = [
        "intfloat/multilingual-e5-large",
        "BAAI/bge-m3",
    ]
    models = light_models + ([] if light else heavy_models)
    rows = []
    print("\n== embedders ==")
    for m in models:
        cfg = Config(embedder=m, label=m.split("/")[-1])
        rows.append(run_one(faq, cfg, {"embedder": m}))
    rows.append(run_one(faq, Config(retriever="bm25", preprocess_doc="lemmatize",
                                    preprocess_query="lemmatize", label="bm25+lemma"),
                       {"embedder": "BM25 (lemmatized)"}))
    return rows


def grid_reranker(faq) -> list[dict]:
    rows = []
    base_embedder = "intfloat/multilingual-e5-base"
    rerankers = [
        None,
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "BAAI/bge-reranker-v2-m3",
    ]
    print("\n== reranker (on top of e5-base, top-20 candidates) ==")
    for r in rerankers:
        label = f"e5-base + {r.split('/')[-1]}" if r else "e5-base (no rerank)"
        cfg = Config(embedder=base_embedder, reranker=r, rerank_top_k=20, label=label)
        rows.append(run_one(faq, cfg, {"reranker": r or "none"}))
    return rows


def grid_final(faq) -> list[dict]:
    rows = []
    print("\n== final stack ==")
    combos = [
        Config(label="baseline MiniLM full"),
        Config(embedder="intfloat/multilingual-e5-base", label="e5-base full"),
        Config(embedder="intfloat/multilingual-e5-base", chunking_method="recursive",
               chunk_size=512, overlap=50, label="e5-base recursive_512"),
        Config(embedder="intfloat/multilingual-e5-base", retriever="hybrid",
               preprocess_doc="lemmatize", preprocess_query="lemmatize",
               label="hybrid e5+bm25 lemma"),
        Config(embedder="intfloat/multilingual-e5-base",
               reranker="BAAI/bge-reranker-v2-m3", rerank_top_k=20,
               label="e5-base + bge-reranker"),
    ]
    for c in combos:
        rows.append(run_one(faq, c, {}))
    return rows


GRIDS = {
    "preprocess": grid_preprocess,
    "chunking": grid_chunking,
    "embedders": grid_embedders,
    "reranker": grid_reranker,
    "final": grid_final,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("grid", choices=list(GRIDS.keys()) + ["all"])
    p.add_argument("--light", action="store_true", help="skip heavy models in embedders grid")
    args = p.parse_args()

    faq = load_faq()
    grids = list(GRIDS.keys()) if args.grid == "all" else [args.grid]
    for g in grids:
        fn = GRIDS[g]
        rows = fn(faq, light=args.light) if g == "embedders" else fn(faq)
        save_grid(rows, g)


if __name__ == "__main__":
    main()
