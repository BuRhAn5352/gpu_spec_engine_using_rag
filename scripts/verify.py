"""Repeatable offline/online smoke checks for the GPU Spec RAG repository."""
from __future__ import annotations

import os
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def compile_sources() -> None:
    for source in (ROOT / "src").glob("*.py"):
        py_compile.compile(str(source), doraise=True)
    print("PASS  Python compilation")


def offline_hybrid_retrieval() -> None:
    """Exercise FAISS + BM25 + RRF with a deterministic local embedding vector."""
    import src.retriever as retriever_module

    class OfflineEmbedding:
        def __init__(self, dimension: int) -> None:
            self.dimension = dimension

        def embed_query(self, _: str) -> list[float]:
            return [1.0] * self.dimension

    original = (retriever_module.account_id, retriever_module.api_key, retriever_module.base_url)
    try:
        retriever_module.account_id = "offline-test"
        retriever_module.api_key = "offline-test"
        retriever_module.base_url = "http://offline.invalid"
        retriever = retriever_module.HybridRetriever()
        retriever.embedder = OfflineEmbedding(retriever.index.d)  # type: ignore[assignment]
        results = retriever.search("GB202 GDDR7 TGP", top_k=5)
    finally:
        retriever_module.account_id, retriever_module.api_key, retriever_module.base_url = original
    if not results:
        raise AssertionError("Hybrid search returned no chunks")
    print(f"PASS  Offline hybrid retrieval ({len(results)} ranked chunks)")


def api_smoke_test() -> None:
    from fastapi.testclient import TestClient
    from src.api import app

    client = TestClient(app)
    assert client.get("/").status_code == 200
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["status"] == "ok"
    print(f"PASS  API home + health ({health.json()['chunk_count']} chunks)")

    if not (os.getenv("CLOUDFLARE_ACCOUNT_ID") and os.getenv("CLOUDFLARE_API_TOKEN")):
        print("SKIP  Live query (.env credentials not configured)")
        return
    query = client.post("/query", json={"question": "What memory is documented for RTX PRO 6000 Blackwell?"})
    if query.status_code == 429:
        print("WARN  Live query rate-limited (HTTP 429)")
    elif query.status_code == 200:
        print("PASS  Live Cloudflare inference")
    else:
        raise AssertionError(f"Live query failed: HTTP {query.status_code}: {query.text}")


if __name__ == "__main__":
    compile_sources()
    offline_hybrid_retrieval()
    api_smoke_test()
