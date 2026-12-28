import json
import re
from pathlib import Path
from typing import Any

from rag_v1 import CHAT_MODEL, Chunk,ollama_post
from rag_v2 import RAGStoreV2

_SCORE_RE = re.compile(r"\b(10|[0-9])\b")

def llm_rerank_score(query: str, chunk: Chunk, model: str = CHAT_MODEL)-> float:
    """
    Pointwise reranker: asks the LLM to score how directly `chunk` answers `query` (0-10).
    Fails closd to 0.0 if the model returns unparseable output.
    """

    prompt = (
        "You are a strict relevance judge. Rate from 0 to 10 how directly the passage "
        "answers the query. Penalize passages that only mention keywords in passing or "
        "explicitly say not to confuse this topic with the query.\n"
        "Respond with ONLY a single integer from 0 to 10.\n\n"
        f"Query: {query}\n"
        f"Passage [{chunk.doc_id} | {chunk.section}]:\n{chunk.text}\n\n"
        "Score:"
    )
    res = ollama_post(
        "/api/generate",
        {
            "model":model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0},
        },
    )
    raw = res.get("response", "").strip()
    match = _SCORE_RE.search(raw)
    return float(match.group(1)) if match else 0.0


class RAGStoreV3(RAGStoreV2):
    def search_reranked(
            self,
            query:str,
            top_k: int =3,
            filters: dict[str, Any] |None = None,
            candidate_pool: int = 10,
            min_score: float=0.0,
    )-> list[tuple[float, float, Chunk]]:
        """
        Stage 1: Hybrid retrieval (dense + BM25+ RRF) fetches `candidate_pool`.
        Stage 2: Pointwise reranker scores each (query, Chunk) pair and reorders.
        Returns list of (rerank_score, rrf_score, Chunk)
        """
        # Over-fetch candidates so the reranker has room to rescue buried chunks
        candidates = self.search_hybrid(
            query,
            top_k= candidate_pool,
            filters=filters,
            candidate_pool=max(candidate_pool, 20),
        )

        if not candidates:
            return []

        reranked: list[tuple[float, float, Chunk]] = []
        for rrf_score, chunk in candidates:
            r_score= llm_rerank_score(query, chunk)
            if r_score >= min_score:
                reranked.append((r_score, rrf_score, chunk))
        reranked.sort(
            key=lambda item : (-item[0], -item[1], item[2].doc_id, item[2].chunk_id)
        )
        return reranked[:top_k]

def answer_v3(
      store: RAGStoreV3,
      question: str,
      filters: dict[str, Any]|None=None,
      min_score: float= 4.0,      
)-> str:
    hits = store.search_reranked(question, top_k=3, filters=filters, min_score=min_score)
    if not hits:
        return "Insufficient context."
    context = "\n\n".join(
        f"[{c.doc_id}#c{c.chunk_id} | section={c.section} | rerank={r_sc:.1f}]\n{c.text}"
        for r_sc, c in hits
    )

    prompt= (
        "Answer OMMLY using the context below. If the answer is not present, say 'Insufficient context.' "
        "Cite sources like [doc_id#c0].\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )

    res = ollama_post("/api/generate", {"model": CHAT_MODEL, "prompt": prompt, "stream":False})
    return res["response"]

if __name__ == "__main__":
    db_path = str(Path(__file__).with_name("rag_v2_stress.db"))
    store = RAGStoreV3(db_path)

    query = "What is the login endpoint HTTP 429 rate limit?"
    print(f"Query: {query!r} (no doc_type filter)\n")
    for r_score, rrf_score, chunk in store.search_reranked(query, top_k=3, filters={"service": "auth"}, candidate_pool=5):
        print(f"  rerank={r_score:.1f} | rrf={rrf_score:.5f} -> {chunk.doc_id}#c{chunk.chunk_id} ({chunk.section})")