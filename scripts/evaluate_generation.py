#!/usr/bin/env python3
import argparse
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

from lib.llm import chat_json
from lib.retrieval import _load_embedder


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

FAITHFULNESS_PROMPT = """Ты — строгий проверяющий. Оцени, опирается ли ответ ТОЛЬКО на приведённые фрагменты.

Вопрос: {q}

Фрагменты:
{ctx}

Ответ модели: {a}

Если каждое утверждение ответа можно вывести из фрагментов — 1.0.
Если в ответе есть факты, которых нет в фрагментах (галлюцинация) — снижай оценку.
Если ответ говорит "не знаю" и фрагменты действительно не содержат ответа — 1.0.

Верни строго JSON: {{"score": 0.0..1.0, "rationale": "коротко"}}"""

RELEVANCY_PROMPT = """Оцени, насколько ответ отвечает на вопрос.

Вопрос: {q}
Ответ: {a}

1.0 — полный точный ответ на вопрос.
0.5 — ответ частичный, по теме, но неполный.
0.0 — не отвечает.
"Не знаю" — 0.0 (даже если честно).

Верни строго JSON: {{"score": 0.0..1.0, "rationale": "коротко"}}"""

CORRECTNESS_PROMPT = """Сравни ответ модели с эталонным ответом.

Вопрос: {q}
Эталон: {gt}
Ответ модели: {a}

1.0 — содержит ту же фактическую информацию что и эталон (формулировка может отличаться).
0.5 — частично совпадает, есть пропуски или неточности.
0.0 — фактически противоречит эталону или не отвечает.

Верни строго JSON: {{"score": 0.0..1.0, "rationale": "коротко"}}"""


def llm_score(prompt: str, judge_model: str) -> tuple[float, str]:
    j = chat_json([{"role": "user", "content": prompt}], model=judge_model)
    if not j or "score" not in j:
        return float("nan"), "(parse error)"
    try:
        s = float(j["score"])
    except Exception:
        return float("nan"), str(j)[:200]
    return max(0.0, min(1.0, s)), str(j.get("rationale", ""))[:300]


def semantic_sim(model, a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    ea = model.encode([a], normalize_embeddings=True)
    eb = model.encode([b], normalize_embeddings=True)
    return float(np.dot(ea[0], eb[0]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path, help="результат generate_answers.py (JSON)")
    p.add_argument("--judge", default="qwen2.5:7b-instruct")
    p.add_argument("--sim-embedder", default="intfloat/multilingual-e5-base")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    rows = data["rows"][: args.limit] if args.limit else data["rows"]
    sim_model = _load_embedder(args.sim_embedder)

    out_rows = []
    sums = {"faith": 0.0, "rel": 0.0, "corr": 0.0, "sim": 0.0}
    counts = {"faith": 0, "rel": 0, "corr": 0, "sim": 0}
    for i, r in enumerate(rows, 1):
        ctx = "\n\n".join(f"[{x['faq_id']}] {x['snippet']}" for x in r["retrieved"]) or "(нет фрагментов)"
        q, a, gt = r["question"], r["generated"], r["ground_truth"]
        t0 = time.time()
        faith_s, faith_r = llm_score(FAITHFULNESS_PROMPT.format(q=q, ctx=ctx, a=a), args.judge)
        rel_s, rel_r = llm_score(RELEVANCY_PROMPT.format(q=q, a=a), args.judge)
        corr_s, corr_r = llm_score(CORRECTNESS_PROMPT.format(q=q, gt=gt, a=a), args.judge)
        sim = semantic_sim(sim_model, a, gt)
        dt = time.time() - t0
        out_rows.append({
            "qid": r["qid"], "expected_id": r["expected_id"],
            "question": q[:100], "generated": a[:200], "ground_truth": gt[:200],
            "faithfulness": round(faith_s, 3) if faith_s == faith_s else None,
            "relevancy": round(rel_s, 3) if rel_s == rel_s else None,
            "correctness": round(corr_s, 3) if corr_s == corr_s else None,
            "semantic_sim": round(sim, 3),
            "faith_rationale": faith_r,
            "rel_rationale": rel_r,
            "corr_rationale": corr_r,
            "seconds": round(dt, 2),
        })
        for k, v in [("faith", faith_s), ("rel", rel_s), ("corr", corr_s), ("sim", sim)]:
            if v == v:
                sums[k] += v
                counts[k] += 1
        if i % 5 == 0:
            print(f"  {i}/{len(rows)} done")

    agg = {f"{k}_avg": round(sums[k] / counts[k], 3) if counts[k] else None
           for k in ("faith", "rel", "corr", "sim")}
    agg["n"] = len(out_rows)
    agg["label"] = data.get("label")

    out_json = args.input.with_name(args.input.stem + "_eval.json")
    out_json.write_text(json.dumps({"summary": agg, "rows": out_rows}, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(f"\n=== {data.get('label')} ===")
    print(json.dumps(agg, ensure_ascii=False, indent=2))
    print(f"saved: {out_json}")


if __name__ == "__main__":
    main()
