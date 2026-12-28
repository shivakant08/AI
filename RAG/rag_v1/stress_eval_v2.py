from pathlib import Path

from eval_v1 import evaluate_retrieval
from rag_v1 import RAGStoreV1
from rag_v2 import RAGStoreV2, cosine_similarity, embed, rrf_fuse

DB_PATH = str(Path(__file__).with_name("rag_v2_stress.db"))


def seed_corpus(store: RAGStoreV1) -> None:
    docs = [
        (
            "runbook_auth",
            """
# Refresh Tokens
Token refresh TTL is 15 minutes. Rotation happens on every /auth/refresh call.
Replay of an old refresh token revokes the entire session family.

# Rate Limits
Login endpoint allows 5 requests per minute per IP before returning HTTP 429.
""",
            {"service": "auth", "doc_type": "runbook", "env": "prod"},
        ),
        (
            "runbook_auth_incident",
            """
# Webhook Retries
Outbound webhook workers back off exponentially after HTTP 429 from partner endpoints.
Do not confuse partner 429 throttling with auth login rate limits.
""",
            {"service": "auth", "doc_type": "incident", "env": "prod"},
        ),
        (
            "runbook_billing",
            """
# Service-to-Service Auth
Billing workers exchange client credentials and rarely touch /auth/refresh.
Invoices are retried every 10 minutes on transient 5xx responses.
""",
            {"service": "billing", "doc_type": "runbook", "env": "prod"},
        ),
    ]
    total_written = 0
    for doc_id, text, meta in docs:
        total_written += store.ingest_doc(doc_id, text, metadata=meta)
    print(f"Seeded/updated chunks: {total_written}")


def inspect_query_breakdown(store: RAGStoreV2, query: str, filters: dict | None = None) -> None:
    cands = store._filtered_rows(filters)
    q_vec = embed(query)

    dense_scored = sorted(
        (((c.doc_id, c.chunk_id), cosine_similarity(q_vec, vec)) for c, vec in cands),
        key=lambda item: item[1],
        reverse=True,
    )
    bm25_scored = store.bm25_rank(query, cands)

    dense_ranks = {key: idx for idx, (key, _) in enumerate(dense_scored, start=1)}
    bm25_ranks = {key: idx for idx, (key, _) in enumerate(bm25_scored, start=1)}
    fused = rrf_fuse([[k for k, _ in dense_scored], [k for k, _ in bm25_scored]], k=60)

    print(f"\nBreakdown for query={query!r} filters={filters}")
    for key, rrf_score in fused:
        d_rank = dense_ranks.get(key, -1)
        b_rank = bm25_ranks.get(key, -1)
        print(f"  {key[0]}#c{key[1]} | dense_rank={d_rank} | bm25_rank={b_rank} | rrf={rrf_score:.5f}")


if __name__ == "__main__":
    # Reset stress DB so the comparison is clean and repeatable
    db_file = Path(DB_PATH)
    if db_file.exists():
        db_file.unlink()

    v1 = RAGStoreV1(DB_PATH)
    seed_corpus(v1)
    v1.conn.close()

    golden_set = [
        {
            "query": "What happens if a refresh token is replayed?",
            "filters": {"service": "auth", "doc_type": "runbook"},
            "expected_refs": [("runbook_auth", 0)],
        },
        {
            "query": "Login endpoint HTTP 429 limit per IP",
            "filters": {"service": "auth", "doc_type": "runbook"},
            "expected_refs": [("runbook_auth", 1)],
        },
        {
            "query": "Which service rarely touches /auth/refresh?",
            "filters": {"service": "billing"},
            "expected_refs": [("runbook_billing", 0)],
        },
    ]

    v1_eval = RAGStoreV1(DB_PATH)
    v2_eval = RAGStoreV2(DB_PATH)

    print("v1 (dense + metadata):", evaluate_retrieval(v1_eval, golden_set, top_k=2, debug=True))
    print("v2 (hybrid + RRF):    ", evaluate_retrieval(v2_eval, golden_set, top_k=2, debug=True))

    inspect_query_breakdown(v2_eval, "HTTP 429 /auth/refresh", filters={"service": "auth"})