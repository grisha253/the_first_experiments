from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

OLLAMA_URL = "http://localhost:11434/v1/chat/completions"

SYSTEM_PROMPT = """Ты — поисковый агент по FAQ приёмной комиссии ВШЭ. Ты НЕ знаешь ответы сам — твоя задача найти их в базе.

Жёсткие правила:
1. ВСЕГДА начинай с tool `search_faq`. Никогда не отвечай без поиска.
2. Если первая выдача не подходит — переформулируй запрос (другие ключевые слова, синонимы, более формально) и поищи ещё раз.
3. Если вопрос составной — разбей и поищи каждую часть.
4. Максимум 3 поиска. После — отвечай по найденному либо признайся что не нашёл.
5. Отвечай по-русски, кратко (1-3 предложения).
6. Не выдумывай. Если в найденных чанках нет ответа — так и скажи."""


JSON_TOOL_RE = re.compile(
    r'\{\s*"name"\s*:\s*"search_faq"\s*,\s*"arguments"\s*:\s*\{[^{}]*"query"\s*:\s*"([^"]+)"',
    re.DOTALL,
)


def _extract_inline_tool_call(content: str) -> str | None:
    if not content:
        return None
    m = JSON_TOOL_RE.search(content)
    return m.group(1).strip() if m else None

TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_faq",
        "description": "Семантический поиск по FAQ ВШЭ. Верни короткий запрос с ключевыми словами на русском.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "ключевые слова поискового запроса на русском"}
            },
            "required": ["query"],
        },
    },
}]


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[dict] = field(default_factory=list)
    retrieved_faq_ids: list[str] = field(default_factory=list)
    iterations: int = 0
    error: str | None = None


def chat(messages: list[dict], model: str, tools=None) -> dict:
    payload = {"model": model, "messages": messages, "stream": False,
               "options": {"temperature": 0.1, "num_predict": 512}}
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())["choices"][0]["message"]


def _do_search(query: str, search_fn, top_k: int, seen_ids: list[str], result: AgentResult,
               iter_idx: int) -> str:
    hits = search_fn(query, top_k)
    result.tool_calls.append({"iter": iter_idx, "query": query,
                              "faq_ids": [fid for fid, _ in hits]})
    for fid, _ in hits:
        if fid not in seen_ids:
            seen_ids.append(fid)
    return "\n\n".join(f"[{fid}] {snip[:400]}" for fid, snip in hits) or "ничего не найдено"


def run_agent(question: str,
              search_fn: Callable[[str, int], list[tuple[str, str]]],
              model: str = "qwen2.5:7b-instruct",
              max_iters: int = 5,
              top_k: int = 5) -> AgentResult:
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    result = AgentResult(answer="")
    seen_ids: list[str] = []

    initial_content = _do_search(question, search_fn, top_k, seen_ids, result, 1)
    messages.append({"role": "assistant", "content": "",
                     "tool_calls": [{"id": "init", "type": "function",
                                     "function": {"name": "search_faq",
                                                  "arguments": json.dumps({"query": question}, ensure_ascii=False)}}]})
    messages.append({"role": "tool", "tool_call_id": "init",
                     "name": "search_faq", "content": initial_content})

    for it in range(1, max_iters):
        result.iterations = it + 1
        try:
            msg = chat(messages, model, tools=TOOLS)
        except Exception as e:
            result.error = str(e)
            return result

        tool_calls = msg.get("tool_calls") or []
        content = (msg.get("content") or "").strip()

        if not tool_calls:
            inline_q = _extract_inline_tool_call(content)
            if inline_q and len(result.tool_calls) < 3:
                inline_content = _do_search(inline_q, search_fn, top_k, seen_ids, result, it + 1)
                messages.append({"role": "assistant", "content": "",
                                 "tool_calls": [{"id": f"inline_{it}", "type": "function",
                                                 "function": {"name": "search_faq",
                                                              "arguments": json.dumps({"query": inline_q}, ensure_ascii=False)}}]})
                messages.append({"role": "tool", "tool_call_id": f"inline_{it}",
                                 "name": "search_faq", "content": inline_content})
                continue
            result.answer = content
            messages.append({"role": "assistant", "content": result.answer})
            break

        messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
        for tc in tool_calls:
            fn = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"])
            except Exception:
                args = {}
            if fn != "search_faq":
                tool_content = f"unknown tool: {fn}"
            else:
                q = args.get("query", "").strip() or question
                tool_content = _do_search(q, search_fn, top_k, seen_ids, result, it + 1)
            messages.append({"role": "tool", "tool_call_id": tc.get("id", ""),
                             "name": fn, "content": tool_content})

    result.retrieved_faq_ids = seen_ids
    if not result.answer:
        result.answer = "(агент не дал финальный ответ за лимит итераций)"
    return result
