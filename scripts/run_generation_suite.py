#!/usr/bin/env python3
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "results"
LIMIT = 30

CONFIGS = [
    {"label": "no_context", "args": ["--no-context"]},
    {"label": "e5_base", "args": ["--embedder", "intfloat/multilingual-e5-base"]},
    {"label": "e5_bge_rerank", "args": ["--embedder", "intfloat/multilingual-e5-base",
                                          "--reranker", "BAAI/bge-reranker-v2-m3"]},
]


def run(cmd):
    print(f"\n$ {' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}")


def main():
    summary = []
    for c in CONFIGS:
        gen_out = RESULTS / f"generation_{c['label']}.json"
        eval_out = RESULTS / f"generation_{c['label']}_eval.json"
        gen_cmd = [sys.executable, str(SCRIPTS / "generate_answers.py"),
                   "--label", c["label"], "--limit", str(LIMIT),
                   "--use-paraphrases", "--output", str(gen_out)] + c["args"]
        run(gen_cmd)
        eval_cmd = [sys.executable, str(SCRIPTS / "evaluate_generation.py"), str(gen_out)]
        run(eval_cmd)
        agg = json.loads(eval_out.read_text(encoding="utf-8"))["summary"]
        summary.append(agg)
        print(f"  -> {agg}")

    out_csv = RESULTS / "generation_suite.csv"
    keys = ["label", "n", "faith_avg", "rel_avg", "corr_avg", "sim_avg"]
    with out_csv.open("w", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for s in summary:
            w.writerow({k: s.get(k) for k in keys})
    (RESULTS / "generation_suite.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved: {out_csv}")


if __name__ == "__main__":
    main()
