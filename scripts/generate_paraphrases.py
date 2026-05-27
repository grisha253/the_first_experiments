#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path

import urllib.request


PROMPT = """Ты — студент, который задаёт вопрос приёмной комиссии ВШЭ своими словами.
Перепиши данный вопрос двумя разными способами:
1. Разговорно, как студент в чате (можно сокращения, неформально, но смысл сохрани).
2. Кратко и по делу (3-8 слов, как поисковый запрос).

Сохраняй смысл вопроса полностью. Без вводных, без нумерации, без префиксов "1)/2)" — только сами вопросы, каждый на новой строке. Без кавычек.

Вопрос: {q}

Два варианта:"""


def call_ollama(model: str, prompt: str, host: str) -> str:
    data = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.7, "num_predict": 200},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{host}/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
    return out.get("response", "")


def parse_two(text: str) -> list[str]:
    lines = [ln.strip(" -•·*1234567890.)\t") for ln in text.strip().splitlines() if ln.strip()]
    lines = [ln for ln in lines if len(ln) > 3]
    return lines[:2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5:7b-instruct")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--faq", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    faq_path = args.faq or root / "data" / "faq.json"
    out_path = args.output or root / "data" / "validation_paraphrases.json"

    faq = json.loads(faq_path.read_text(encoding="utf-8"))
    if args.limit:
        faq = faq[:args.limit]

    results = []
    for i, item in enumerate(faq, 1):
        t0 = time.time()
        try:
            resp = call_ollama(args.model, PROMPT.format(q=item["question"]), args.host)
            paraphrases = parse_two(resp)
        except Exception as e:
            print(f"[{i}/{len(faq)}] {item['id']} ERROR: {e}")
            paraphrases = []
        dt = time.time() - t0
        print(f"[{i}/{len(faq)}] {item['id']} ({dt:.1f}s) -> {len(paraphrases)} paraphrases")
        for p in paraphrases:
            print(f"    > {p[:120]}")
        results.append({"id": item["id"], "original": item["question"], "paraphrases": paraphrases})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nsaved: {out_path}")


if __name__ == "__main__":
    main()
