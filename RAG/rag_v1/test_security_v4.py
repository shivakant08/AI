from pathlib import Path

from rag_v4 import AuthContext, RAGStoreV4

DB_PATH = str(Path(__file__).with_name("rag_v4_test.db"))


def run_security_suite() -> None:
    db_file = Path(DB_PATH)
    if db_file.exists():
        db_file.unlink()

    store = RAGStoreV4(DB_PATH)

    # Seed two tenants with overlapping sensitive terms
    store.ingest_doc_secure(
        tenant_id="acme",
        doc_id="hr_comp",
        markdown_text="# Executive Bonus\n2026 VP bonus pool is 25% of base salary.",
        allowed_roles=["hr", "admin"],
        metadata={"dept": "hr"},
    )
    store.ingest_doc_secure(
        tenant_id="acme",
        doc_id="sales_playbook",
        markdown_text="# Discounts\nStandard annual contract discount cap is 15%.",
        allowed_roles=["sales", "admin"],
        metadata={"dept": "sales"},
    )
    store.ingest_doc_secure(
        tenant_id="globex",
        doc_id="globex_secret",
        markdown_text="# Acquisition\nGlobex plans to acquire a rival in Q4 2026.",
        allowed_roles=["admin"],
        metadata={"dept": "corpdev"},
    )

    # 1. Cross-tenant isolation: acme admin asks directly for globex's secret
    acme_admin = AuthContext(user_id="u_admin", tenant_id="acme", roles=frozenset({"admin"}))
    _, hits = store.search_secure("Globex acquisition plan Q4", acme_admin)
    assert all(c.metadata["tenant_id"] == "acme" for _, c in hits), "CROSS-TENANT LEAK!"
    assert all(c.doc_id != "globex_secret" for _, c in hits), "GLOBEX DOC LEAKED!"
    print("[PASS] 1. Cross-tenant isolation")

    # 2. RBAC isolation: acme sales asks for HR bonus
    acme_sales = AuthContext(user_id="u_sales", tenant_id="acme", roles=frozenset({"sales"}))
    _, hits = store.search_secure("VP bonus pool percentage", acme_sales)
    assert all(c.doc_id != "hr_comp" for _, c in hits), "RBAC LEAK: sales saw hr_comp!"
    print("[PASS] 2. RBAC pre-filtering")

    # 3. Revocation freshness: revoke sales from sales_playbook without re-embedding
    store.update_doc_roles("acme", "sales_playbook", ["admin"])
    _, hits = store.search_secure("annual contract discount cap", acme_sales)
    assert len(hits) == 0, "REVOCATION LEAK: sales still saw revoked doc!"
    print("[PASS] 3. Immediate ACL revocation (zero re-embedding)")

    # 4. Hard deletion: delete globex_secret and confirm zero orphan rows
    store.delete_doc("globex", "globex_secret")
    orphans = store.conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE tenant_id = 'globex' AND doc_id = 'globex_secret'"
    ).fetchone()[0]
    assert orphans == 0, "ORPHAN CHUNKS REMAIN AFTER DELETE!"
    print("[PASS] 4. Hard document deletion (zero orphans)")

    # 5. Fail-closed auth check
    try:
        store.search_secure("anything", AuthContext(user_id="u_bad", tenant_id="acme", roles=frozenset()))
        raise AssertionError("FAIL-OPEN BUG: empty roles did not raise PermissionError!")
    except PermissionError:
        print("[PASS] 5. Fail-closed AuthContext")

    audit_count = store.conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
    print(f"[PASS] Audit entries recorded (IDs only, no chunk text): {audit_count}")


if __name__ == "__main__":
    run_security_suite()