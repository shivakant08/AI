import hashlib
import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_v1 import Chunk, chunk_markdown, cosine_similarity, embed
from rag_v2 import rrf_fuse
from rag_v3 import RAGStoreV3

DEFAULT_V4_DB = str(Path(__file__).with_name("rag_v4.db"))


@dataclass(frozen=True)
class AuthContext:
    """
    Server-side identity derived from a verified session/JWT.
    NEVER construct this from LLM output or untrusted client body fields.
    """
    user_id: str
    tenant_id: str
    roles: frozenset[str]

    def validate(self) -> None:
        if not self.user_id or not self.tenant_id or not self.roles:
            # Fail closed: never allow an unscoped query through.
            raise PermissionError("Invalid AuthContext: user_id, tenant_id, and roles are required.")


class RAGStoreV4(RAGStoreV3):
    def __init__(self, db_path: str = DEFAULT_V4_DB):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                tenant_id TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                chunk_id INTEGER NOT NULL,
                section TEXT NOT NULL,
                text TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                allowed_roles_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                PRIMARY KEY (tenant_id, doc_id, chunk_id)
            )
            """
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_tenant_doc ON chunks(tenant_id, doc_id)"
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                query_id TEXT PRIMARY KEY,
                ts_utc TEXT NOT NULL,
                user_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                roles_json TEXT NOT NULL,
                filters_json TEXT NOT NULL,
                returned_refs_json TEXT NOT NULL,
                abstained INTEGER NOT NULL
            )
            """
        )
        self.conn.commit()

    def ingest_doc_secure(
        self,
        tenant_id: str,
        doc_id: str,
        markdown_text: str,
        allowed_roles: list[str],
        metadata: dict[str, Any] | None = None,
        max_chars: int = 450,
    ) -> int:
        if not tenant_id or not doc_id or not allowed_roles:
            raise ValueError("tenant_id, doc_id, and at least one allowed_role are required.")

        meta = metadata or {}
        roles_sorted = sorted(set(allowed_roles))
        pieces = chunk_markdown(markdown_text, max_chars=max_chars)

        existing_hashes = {
            row[0]: row[1]
            for row in self.conn.execute(
                "SELECT chunk_id, content_hash FROM chunks WHERE tenant_id = ? AND doc_id = ?",
                (tenant_id, doc_id),
            ).fetchall()
        }

        written = 0
        for idx, (section, text) in enumerate(pieces):
            enriched_text = f"[{doc_id} | {section}]\n{text}"
            digest = hashlib.sha256(enriched_text.encode("utf-8")).hexdigest()
            if existing_hashes.get(idx) != digest:
                vec = embed(enriched_text)
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks (
                        tenant_id, doc_id, chunk_id, section, text,
                        content_hash, allowed_roles_json, metadata_json, embedding_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tenant_id,
                        doc_id,
                        idx,
                        section,
                        text,
                        digest,
                        json.dumps(roles_sorted),
                        json.dumps(meta),
                        json.dumps(vec),
                    ),
                )
                written += 1
            else:
                # Still sync ACLs/metadata even when text content didn't change!
                self.conn.execute(
                    """
                    UPDATE chunks
                    SET allowed_roles_json = ?, metadata_json = ?
                    WHERE tenant_id = ? AND doc_id = ? AND chunk_id = ?
                    """,
                    (json.dumps(roles_sorted), json.dumps(meta), tenant_id, doc_id, idx),
                )

        # Prune stale tail chunks for this (tenant_id, doc_id)
        self.conn.execute(
            "DELETE FROM chunks WHERE tenant_id = ? AND doc_id = ? AND chunk_id >= ?",
            (tenant_id, doc_id, len(pieces)),
        )
        self.conn.commit()
        return written

    def delete_doc(self, tenant_id: str, doc_id: str) -> int:
        """Hard-delete a document and all of its chunks for a tenant (zero orphans)."""
        cur = self.conn.execute(
            "DELETE FROM chunks WHERE tenant_id = ? AND doc_id = ?",
            (tenant_id, doc_id),
        )
        self.conn.commit()
        return cur.rowcount

    def update_doc_roles(self, tenant_id: str, doc_id: str, new_roles: list[str]) -> int:
        """Propagate ACL tightening or revocation without re-embedding text."""
        if not new_roles:
            return self.delete_doc(tenant_id, doc_id)
        cur = self.conn.execute(
            "UPDATE chunks SET allowed_roles_json = ? WHERE tenant_id = ? AND doc_id = ?",
            (json.dumps(sorted(set(new_roles))), tenant_id, doc_id),
        )
        self.conn.commit()
        return cur.rowcount

    def _authorized_rows(
        self,
        auth: AuthContext,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[Chunk, list[float]]]:
        """Pre-filter by tenant_id in SQL, then enforce RBAC + metadata before any scoring."""
        auth.validate()
        rows = self.conn.execute(
            """
            SELECT tenant_id, doc_id, chunk_id, section, text,
                   allowed_roles_json, metadata_json, embedding_json
            FROM chunks
            WHERE tenant_id = ?
            """,
            (auth.tenant_id,),
        ).fetchall()

        authorized: list[tuple[Chunk, list[float]]] = []
        for row_tenant, doc_id, chunk_id, section, text, roles_json, meta_json, emb_json in rows:
            # Defense in depth: verify tenant match again in Python
            if row_tenant != auth.tenant_id:
                continue
            allowed = set(json.loads(roles_json))
            if not (auth.roles & allowed):
                continue
            meta = json.loads(meta_json)
            if filters and not all(meta.get(k) == v for k, v in filters.items()):
                continue
            chunk = Chunk(
                doc_id=doc_id,
                chunk_id=chunk_id,
                section=section,
                text=text,
                metadata={**meta, "tenant_id": row_tenant, "allowed_roles": sorted(allowed)},
            )
            authorized.append((chunk, json.loads(emb_json)))
        return authorized

    def _log_audit(
        self,
        auth: AuthContext,
        filters: dict[str, Any] | None,
        returned_refs: list[str],
        abstained: bool,
    ) -> str:
        """Log IDs and decisions only—never raw document text."""
        query_id = str(uuid.uuid4())
        self.conn.execute(
            """
            INSERT INTO audit_log (
                query_id, ts_utc, user_id, tenant_id, roles_json,
                filters_json, returned_refs_json, abstained
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                query_id,
                datetime.now(timezone.utc).isoformat(),
                auth.user_id,
                auth.tenant_id,
                json.dumps(sorted(auth.roles)),
                json.dumps(filters or {}),
                json.dumps(returned_refs),
                int(abstained),
            ),
        )
        self.conn.commit()
        return query_id

    def search_secure(
        self,
        query: str,
        auth: AuthContext,
        top_k: int = 3,
        filters: dict[str, Any] | None = None,
        candidate_pool: int = 20,
        rrf_k: int = 60,
    ) -> tuple[str, list[tuple[float, Chunk]]]:
        """
        Pre-filtered hybrid search (dense + BM25 + RRF) with audit logging.
        Returns (query_id, [(rrf_score, Chunk), ...]).
        """
        auth.validate()
        candidates = self._authorized_rows(auth, filters=filters)
        if not candidates or not query.strip():
            qid = self._log_audit(auth, filters, [], abstained=True)
            return qid, []

        by_key = {(c.doc_id, c.chunk_id): c for c, _ in candidates}
        q_vec = embed(query)
        dense_scored = sorted(
            (((c.doc_id, c.chunk_id), cosine_similarity(q_vec, vec)) for c, vec in candidates),
            key=lambda item: (-item[1], item[0]),
        )[:candidate_pool]
        bm25_scored = self.bm25_rank(query, candidates)[:candidate_pool]

        fused = rrf_fuse(
            [[k for k, _ in dense_scored], [k for k, _ in bm25_scored]],
            k=rrf_k,
        )[:top_k]

        results = [(score, by_key[key]) for key, score in fused if key in by_key]
        refs = [f"{c.doc_id}#c{c.chunk_id}" for _, c in results]
        qid = self._log_audit(auth, filters, refs, abstained=(len(results) == 0))
        return qid, results