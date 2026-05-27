import math


def hit_at_k(ranked_ids: list[str], expected_id: str, k: int) -> int:
    return 1 if expected_id in ranked_ids[:k] else 0


def reciprocal_rank(ranked_ids: list[str], expected_id: str) -> float:
    try:
        return 1.0 / (ranked_ids.index(expected_id) + 1)
    except ValueError:
        return 0.0


def ndcg_at_k(ranked_ids: list[str], expected_id: str, k: int) -> float:
    dcg = 0.0
    for i, rid in enumerate(ranked_ids[:k]):
        if rid == expected_id:
            dcg += 1.0 / math.log2(i + 2)
    idcg = 1.0
    return dcg / idcg if idcg > 0 else 0.0


def aggregate(per_query: list[dict], k_values: tuple[int, ...] = (1, 3, 5, 10)) -> dict:
    n = len(per_query)
    out: dict = {"n": n}
    for k in k_values:
        out[f"Hit@{k}"] = round(sum(q[f"hit@{k}"] for q in per_query) / n, 4)
        out[f"nDCG@{k}"] = round(sum(q[f"ndcg@{k}"] for q in per_query) / n, 4)
    out["MRR"] = round(sum(q["rr"] for q in per_query) / n, 4)
    return out
