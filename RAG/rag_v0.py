import json
import math
import sqlite3
import urllib.request
from dataclasses import dataclass

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen2.5:3b"

@dataclass
class Chunk:
    doc_id: str
    chunk_id:int
    text: str

def ollama_post(path:str, payload: dict)->dict:
    req= urllib.request.Request(
        f"{OLLAMA_URL}{path}",
        data= json.dumps(payload).encode("utf-8"),
        headers= {"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as res:
        return json.loads(res.read().decode("utf-8"))

def embed(text:str)-> list[float]:
    data= ollama_post("/api/embed", {"model":EMBED_MODEL, "prompt":text})
    if "embeddings" in data and data["embeddings"]:
        return data["embeddings"][0]

    legacy = ollama_post("/api/embeddings", {"model": EMBED_MODEL, "prompt": text})
    if "embedding" in legacy:
        return legacy["embedding"]
    raise KeyError(f"Unexpected embedding response keys: {list(data.keys())}")



def cosine_similarity(a: list[float], b: list[float])-> float:
    dot = sum(x*y for x,y in zip(a,b))
    norm_a = math.sqrt(sum(x*x for x in a))
    norm_b = math.sqrt(sum(y*y for y in b))
    return dot / (norm_a * norm_b + 1e-12)

def chunk_size(text:str, size: int=400, overlap: int=60)-> list[str]:
    step = max(1, size-overlap)
    return [text[i: i+size].strip() for i in range(0, len(text), step) if text[i: i+size].strip()]


class TinyRAGStore:
    def __init__(self, db_path: str="rag_v0.db"):
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            """
        CREATE TABLE IF NOT EXISTS chunks (
                doc_id TEXT,
                chunk_id INTEGER,
                text TEXT,
                embedding TEXT,
                PRIMARY KEY (doc_id, chunk_id)
            )
            """
        )
        self.conn.commit()

    def ingest(self, doc_id: str, text:str)->None:
        for idx, piece in enumerate(chunk_size(text)):
            vec = embed(piece)
            self.conn.execute(
                "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?)",
                (doc_id, idx, piece, json.dumps(vec)),
            )
        self.conn.commit()

    def search(self, query:str, top_k:int=3)-> list[tuple[float, Chunk]]:
        q_vec = embed(query)
        rows = self.conn.execute("SELECT doc_id, chunk_id, text, embedding FROM chunks").fetchall()
        scored= []
        for doc_id, chunk_id, text, emb_json in rows:
            score = cosine_similarity(q_vec, json.loads(emb_json))
            scored.append((score, Chunk(doc_id, chunk_id, text)))
        scored.sort(key= lambda item: item[0], reverse= True)
        return scored[:top_k]


def answer(store:TinyRAGStore, question: str)-> str:
    hits = store.search(question, top_k=3)
    context = "\n\n".join(
        f"[{c.doc_id}#c{c.chunk_id} | score={score:.3f}]\n{c.text}"
        for score, c in hits
    )

    prompt = (
        "Answer ONLY using the context below. If the answer is not present, say 'Insufficient Context.' "
        "Cite sources like [doc_id#c0].\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    res = ollama_post("/api/generate", {"model":CHAT_MODEL, "prompt": prompt, "stream": False})
    return res["response"]

if __name__ == "__main__":
    store = TinyRAGStore()
    store.ingest(
        "runbook_auth",
        "Token refresh TTL is 15 minutes. Rotation happens on every /auth/refresh call. "
        "Replay of an old refresh token revokes the entire session family.",
    )
    print(answer(store, "What happens if a refresh token is replayed?"))