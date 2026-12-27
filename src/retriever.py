"""Hybrid FAISS + BM25 retrieval fused with Reciprocal Rank Fusion."""
from __future__ import annotations

import pickle
import os
import time
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

from src.ingest import Chunk, EMBEDDING_MODEL, INDEX_DIR, tokenize

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
api_token = os.getenv("CLOUDFLARE_API_TOKEN")
base_url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"
api_key = api_token


class HybridRetriever:
    
    def __init__(self, index_dir: Path = INDEX_DIR) -> None:
        
        required = [index_dir / "faiss.index", index_dir / "bm25.pkl", index_dir / "chunks.pkl"]
        
        if any(not path.exists() for path in required):
            raise FileNotFoundError("Index missing. Run `uv run python src/ingest.py` first.")
        
        self.index = faiss.read_index(str(index_dir / "faiss.index"))
        
        with (index_dir / "bm25.pkl").open("rb") as handle:
            self.bm25 = pickle.load(handle)
            
        with (index_dir / "chunks.pkl").open("rb") as handle:
            self.chunks = [Chunk.model_validate(item) for item in pickle.load(handle)]
            
        if not account_id or not api_key:
            raise RuntimeError("CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be set in .env.")
        
        self.embedder = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=base_url,
            api_key=api_key,
            check_embedding_ctx_length=False,
        )

    def _embed_query_with_retry(self, query: str) -> list[float]:
        """Retry only transient Cloudflare embedding requests."""
        
        for attempt in range(3):
            try:
                return self.embedder.embed_query(query)
            
            except Exception as error:
                status = getattr(error, "status_code", None)
                transient = status == 429 or (isinstance(status, int) and status >= 500)
                if not transient or attempt == 2:
                    raise
                time.sleep(0.25 * (2**attempt))
        raise RuntimeError("Cloudflare embedding retry loop unexpectedly exhausted")

    def search(self, query: str, top_k: int = 5, rrf_k: int = 60) -> list[Chunk]:
        
        dense_vector = np.asarray([self._embed_query_with_retry(query)], dtype="float32")
        
        if dense_vector.shape[1] != self.index.d:
            raise RuntimeError(
                f"Embedding dimension ({dense_vector.shape[1]}) does not match the FAISS index ({self.index.d}). "
                "Rebuild the index with `uv run python src/ingest.py`."
            )
            
        faiss.normalize_L2(dense_vector)
        
        dense_count = min(20, len(self.chunks))
        _, dense_ids = self.index.search(dense_vector, dense_count)
        lexical_scores = self.bm25.get_scores(tokenize(query))
        bm25_ids = np.argsort(lexical_scores)[::-1][:dense_count]
        scores: dict[int, float] = {}
        
        for rank, item_id in enumerate(dense_ids[0], start=1):
            if item_id >= 0:
                scores[int(item_id)] = scores.get(int(item_id), 0.0) + 1 / (rrf_k + rank)
                
        for rank, item_id in enumerate(bm25_ids, start=1):
            scores[int(item_id)] = scores.get(int(item_id), 0.0) + 1 / (rrf_k + rank)
        return [self.chunks[item_id] for item_id, _ in sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]]

    def search_multi(self, queries: list[str], per_query: int = 4, top_k: int = 6) -> list[Chunk]:
        """Retrieve each entity independently, then fairly merge unique chunks.

        A round-robin first pass reserves one strong result for every sub-query,
        preventing a heavily documented GPU from crowding out its comparison peer.
        """
        ranked_lists = [self.search(query, top_k=per_query) for query in queries if query.strip()]
        if not ranked_lists:
            return []
        
        selected: list[Chunk] = []
        seen: set[tuple[str, int, int]] = set()
        
        for rank in range(per_query):
            for results in ranked_lists:
                if rank >= len(results):
                    continue
                chunk = results[rank]
                key = (chunk.source_file, chunk.page, chunk.id)
                if key not in seen:
                    selected.append(chunk)
                    seen.add(key)
                    if len(selected) == top_k:
                        return selected
        return selected[:top_k]
