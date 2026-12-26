from pathlib import Path

from rag_v1 import RAGStoreV1

DB_PATH = str(Path(__file__).with_name("rag_v1.db"))


def evaluate_retrieval(
    store: RAGStoreV1, cases: list[dict], top_k: int = 3, debug: bool = True
) -> dict[str, float]:
    hits = 0
    reciprocal_ranks: list[float] = []

    for case in cases:
        expected = set(case["expected_refs"])
        results = store.search(case["query"], top_k=top_k, filters=case.get("filters"))
        ranked_refs = [(c.doc_id, c.chunk_id) for _, c in results]

        matched = any(ref in expected for ref in ranked_refs)
        if matched:
            hits += 1

        rr = 0.0
        for rank, ref in enumerate(ranked_refs, start=1):
            if ref in expected:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

        if debug and not matched:
            print(
                f"[MISS] q={case['query']!r} expected={sorted(expected)} got={ranked_refs}"
            )

    n = max(1, len(cases))
    return {
        f"hit@{top_k}": hits / n,
        "mrr": sum(reciprocal_ranks) / n,
    }


if __name__ == "__main__":
    store = RAGStoreV1(DB_PATH)
    row_count = store.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    if row_count == 0:
        store.ingest_doc(
            "runbook_auth",
            """
# Refresh Tokens
Token refresh TTL is 15 minutes. Rotation happens on every /auth/refresh call.
Replay of an old refresh token revokes the entire session family.

# Rate Limits
Login endpoint allows 5 requests per minute per IP before returning HTTP 429.
""",
            metadata={"service": "auth", "doc_type": "runbook", "env": "prod"},
        )

    golden_set = [
        {
            "query": "What happens if a refresh token is replayed?",
            "filters": {"service": "auth"},
            "expected_refs": [("runbook_auth", 0)],
        },
        {
            "query": "How many login attempts per minute are allowed?",
            "filters": {"service": "auth"},
            "expected_refs": [("runbook_auth", 1)],
        },
    ]
    print(evaluate_retrieval(store, golden_set, top_k=2))