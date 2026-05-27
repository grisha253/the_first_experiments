import json
import re
import urllib.request

OLLAMA_URL = "http://localhost:11434/v1/chat/completions"


def chat(messages: list[dict], model: str = "qwen2.5:7b-instruct",
         temperature: float = 0.1, num_predict: int = 512) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": num_predict},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        out = json.loads(r.read())
    return (out["choices"][0]["message"].get("content") or "").strip()


def chat_json(messages: list[dict], model: str = "qwen2.5:7b-instruct") -> dict | None:
    text = chat(messages, model=model, temperature=0.0, num_predict=400)
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        try:
            fixed = re.sub(r",\s*([}\]])", r"\1", m.group(0))
            return json.loads(fixed)
        except Exception:
            return None
