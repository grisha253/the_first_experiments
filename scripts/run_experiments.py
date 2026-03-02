#!/usr/bin/env python3

import json
import subprocess
import sys
from pathlib import Path

CHUNK_SIZES = [None, 1024, 512, 256]

EMBEDDERS = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
]


def run_cmd(cmd: list[str], cwd: Path) -> bool:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(r.stderr or r.stdout, file=sys.stderr)
        return False
    if r.stdout:
        print(r.stdout.strip())
    return True


def main():
    root = Path(__file__).resolve().parent.parent
    scripts = root / "scripts"
    results = []

    for embedder in EMBEDDERS:
        for chunk_size in CHUNK_SIZES:
            label_cs = chunk_size if chunk_size is not None else "full"
            print(f"\nembedder={embedder}, chunk={label_cs}")

            build = [
                sys.executable,
                str(scripts / "build_index.py"),
                "--embedder", embedder,
                "--db", str(root / "data" / "chroma_db"),
            ]
            if chunk_size is not None:
                build.extend(["--chunk-size", str(chunk_size)])
            if not run_cmd(build, root):
                continue

            eval_cmd = [
                sys.executable,
                str(scripts / "evaluate_retrieval.py"),
                "--embedder", embedder,
                "--db", str(root / "data" / "chroma_db"),
                "-o", str(root / "data" / "retrieval_metrics.json"),
            ]
            if not run_cmd(eval_cmd, root):
                continue

            metrics_path = root / "data" / "retrieval_metrics.json"
            if metrics_path.exists():
                data = json.loads(metrics_path.read_text(encoding="utf-8"))
                results.append({
                    "embedder": embedder.split("/")[-1],
                    "chunk_size": label_cs,
                    **data["hit_at_k"],
                    "MRR": data["MRR"],
                })

    out_path = root / "data" / "retrieval_experiments.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nresults saved to {out_path}")


if __name__ == "__main__":
    main()
