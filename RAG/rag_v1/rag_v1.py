import hashlib
import json
import math
import re
import sqlite3
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen2.5:3b"
DEFAULT_DB_PATH = str(Path(__file__).with_name("rag_v1.db"))


@dataclass
class Chunk:
    doc_id: str
    chunk_id: int
    section: str
    text: str
    metadata: dict[str, Any]


def ollama_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{OLLAMA_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as res:
        return json.loads(res.read().decode("utf-8"))


def embed(text: str) -> list[float]:
    data = ollama_post("/api/embed", {"model": EMBED_MODEL, "input": text})
    vectors = data.get("embeddings")
    if isinstance(vectors, list) and vectors:
        return vectors[0]

    legacy = ollama_post("/api/embeddings", {"model": EMBED_MODEL, "prompt": text})
    if "embedding" in legacy:
        return legacy["embedding"]

    raise KeyError(f"Unexpected embedding response keys: {list(data.keys())}")


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b + 1e-12)


def _split_long_block(block: str, max_chars: int = 450, overlap: int = 60) -> list[str]:
    if len(block) <= max_chars:
        return [block.strip()]
    parts: list[str] = []
    start = 0
    while start < len(block):
        end = min(len(block), start + max_chars)
        if end < len(block):
            split_at = max(
                block.rfind(". ", start, end),
                block.rfind("\n", start, end),
                block.rfind(" ", start, end),
            )
            if split_at > start + (max_chars // 2):
                end = split_at + 1
        piece = block[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(block):
            break
        start = max(start + 1, end - overlap)
    return parts


def chunk_markdown(
    markdown_text: str, max_chars: int = 450, overlap: int = 60
) -> list[tuple[str, str]]:
    """
    Returns (section_title, chunk_text) pairs while preserving fenced code blocks
    and attaching Markdown headings as context.
    """
    lines = markdown_text.splitlines()
    current_section = "root"
    buffer: list[str] = []
    sections: list[tuple[str, str]] = []
    in_fence = False

    def flush_section() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_section, body))
        buffer.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            buffer.append(line)
            continue

        if not in_fence and re.match(r"^#{1,4}\s+", stripped):
            flush_section()
            current_section = re.sub(r"^#{1,4}\s+", "", stripped).strip()
            continue

        buffer.append(line)

    flush_section()

    chunks: list[tuple[str, str]] = []
    for section, body in sections:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        current = ""
        for para in paragraphs:
            candidate = f"{current}\n\n{para}".strip() if current else para
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append((section, current))
                    current = ""
                for piece in _split_long_block(para, max_chars=max_chars, overlap=overlap):
                    chunks.append((section, piece))

        if current:
            chunks.append((section, current))
    return chunks


class RAGStoreV1:
    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                doc_id TEXT NOT NULL,
                chunk_id INTEGER NOT NULL,
                section TEXT NOT NULL,
                text TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                PRIMARY KEY (doc_id, chunk_id)
            )
            """
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_chunk_doc ON chunks(doc_id)")
        self.conn.commit()

    def ingest_doc(
        self,
        doc_id: str,
        markdown_text: str,
        metadata: dict[str, Any] | None = None,
        max_chars: int = 450,
    ) -> int:
        meta = metadata or {}
        pieces = chunk_markdown(markdown_text, max_chars=max_chars)
        existing_hashes = {
            row[0]: row[1]
            for row in self.conn.execute(
                "SELECT chunk_id, content_hash FROM chunks WHERE doc_id=?",
                (doc_id,),
            ).fetchall()
        }

        written = 0
        for idx, (section, text) in enumerate(pieces):
            enriched_text = f"[{doc_id} | {section}]\n{text}"
            digest = hashlib.sha256(enriched_text.encode("utf-8")).hexdigest()
            if existing_hashes.get(idx) == digest:
                continue
            vec = embed(enriched_text)
            self.conn.execute(
                """
                INSERT OR REPLACE INTO chunks
                (doc_id, chunk_id, section, text, content_hash, metadata_json, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, idx, section, text, digest, json.dumps(meta), json.dumps(vec)),
            )
            written += 1

        self.conn.execute(
            "DELETE FROM chunks WHERE doc_id=? AND chunk_id >= ?",
            (doc_id, len(pieces)),
        )
        self.conn.commit()
        return written

    def search(
        self, query: str, top_k: int = 3, filters: dict[str, Any] | None = None
    ) -> list[tuple[float, Chunk]]:
        q_vec = embed(query)
        rows = self.conn.execute(
            "SELECT doc_id, chunk_id, section, text, metadata_json, embedding_json FROM chunks"
        ).fetchall()

        scored: list[tuple[float, Chunk]] = []
        for doc_id, chunk_id, section, text, meta_json, emb_json in rows:
            meta = json.loads(meta_json)
            if filters and not all(meta.get(k) == v for k, v in filters.items()):
                continue
            score = cosine_similarity(q_vec, json.loads(emb_json))
            scored.append(
                (
                    score,
                    Chunk(
                        doc_id=doc_id,
                        chunk_id=chunk_id,
                        section=section,
                        text=text,
                        metadata=meta,
                    ),
                )
            )
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]


def answer(store: RAGStoreV1, question: str, filters: dict[str, Any] | None = None) -> str:
    hits = store.search(question, top_k=3, filters=filters)
    if not hits:
        return "Insufficient context."
    context = "\n\n".join(
        f"[{c.doc_id}#c{c.chunk_id} | section={c.section} | score={score:.3f}]\n{c.text}"
        for score, c in hits
    )

    prompt = (
        "Answer ONLY using the context below. If the answer is not present, say 'Insufficient context.' "
        "Cite sources like [doc_id#c0].\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    res = ollama_post("/api/generate", {"model": CHAT_MODEL, "prompt": prompt, "stream": False})
    return res["response"]


if __name__ == "__main__":
    store = RAGStoreV1()
    written = store.ingest_doc(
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
    print(f"Chunks written: {written}")
    print(answer(store, "What happens if a refresh token is replayed?", filters={"service": "auth"}))