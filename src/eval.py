"""Compare dense-only retrieval against the self-correcting hybrid workflow"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.graph import REFUSAL_MESSAGE, answer_question
from src.retriever import HybridRetriever


def vector_only(retriever: HybridRetriever, question: str) -> list[str]:
    vector = np.asarray([retriever.embedder.embed_query(question)], dtype="float32")
    faiss.normalize_L2(vector)
    _, ids = retriever.index.search(vector, min(5, len(retriever.chunks)))
    return [retriever.chunks[int(i)].source_file for i in ids[0] if i >= 0]


def main() -> None:
    dataset = json.loads((ROOT / "eval_dataset.json").read_text(encoding="utf-8"))

    retriever = HybridRetriever()
    naive_hits = hybrid_hits = hybrid_refusals = real_count = trap_count = 0

    for item in dataset:
        naive = vector_only(retriever, item["question"])
        try:
            state = answer_question(item["question"])
        except Exception as error:
            if getattr(error, "status_code", None) == 429:
                print("Evaluation stopped: Cloudflare Workers AI returned HTTP 429 (rate limited).")
                return
            raise
        # Recall@5 is measured from pre-grade retrieval candidates, not from
        # citations which may contain up to six post-grade chunks.
        hybrid = [str(chunk["source_file"]) for chunk in state["retrieved_documents"][:5]]
        if item["trap"]:
            trap_count += 1
            refused = str(state["generation"]).strip() == REFUSAL_MESSAGE
            hybrid_refusals += refused
            # Vector-only RAG has no refusal mechanism, so its accuracy is 0%.
        else:
            real_count += 1
            naive_hits += item["source_file"] in naive
            hybrid_hits += item["source_file"] in hybrid
        print(f"{'TRAP' if item['trap'] else 'REAL'} | {item['question']} | retries={state['retry_count']}")
    print("\nMethod              Recall@5     Refusal Accuracy")
    print(f"Naive Vector-Only   {naive_hits/real_count:.1%}       {0.0:.1%}")
    print(f"Hybrid CRAG         {hybrid_hits/real_count:.1%}       {hybrid_refusals/trap_count:.1%}")


if __name__ == "__main__":
    main()
