## Final configuration

`multilingual-e5-base` + `bge-reranker-v2-m3` + `qwen2.5:7b-instruct` via Ollama. On paraphrased queries: Hit@1 0.846, MRR 0.876, faithfulness 0.741.

## Setup

```bash
pip install -r requirements.txt
brew install ollama && brew services start ollama
ollama pull qwen2.5:7b-instruct
```

## Run

Interactive demo with the final configuration:

```bash
HF_HUB_DISABLE_XET=1 python3 scripts/demo.py
```

Reproduce the experiments from the report:

```bash
HF_HUB_DISABLE_XET=1 python3 scripts/run_paraphrase_grid.py
HF_HUB_DISABLE_XET=1 python3 scripts/run_generation_suite.py
```
