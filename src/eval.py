"""Compare dense-only retrieval against the self-correcting hybrid workflow."""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from src.graph import answer_question
from src.retriever import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]


def vector_only(retriever: HybridRetriever, question: str) -> list[str]:
    vector = np.asarray([retriever.embedder.embed_query(question)], dtype="float32")
    faiss.normalize_L2(vector)
    _, ids = retriever.index.search(vector, min(5, len(retriever.chunks)))
    return [retriever.chunks[int(i)].source_file for i in ids[0] if i >= 0]


def main() -> None:
    dataset = json.loads((ROOT / "eval_dataset.json").read_text(encoding="utf-8"))
    retriever = HybridRetriever()
    naive_hits = hybrid_hits = naive_refusals = hybrid_refusals = real_count = trap_count = 0
    for item in dataset:
        naive = vector_only(retriever, item["question"])
        state = answer_question(item["question"])
        hybrid = [str(c["source_file"]) for c in state["citations"]]
        if item["trap"]:
            trap_count += 1
            refused = "insufficient data" in str(state["generation"]).lower()
            hybrid_refusals += refused
            # Naive RAG always retrieves, thus it is not a valid refusal baseline.
        else:
            real_count += 1
            naive_hits += item["source_file"] in naive
            hybrid_hits += item["source_file"] in hybrid
        print(f"{'TRAP' if item['trap'] else 'REAL'} | {item['question']} | retries={state['retry_count']}")
    print("\nMethod              Recall@5     Refusal Accuracy")
    print(f"Naive Vector-Only   {naive_hits/real_count:.1%}       {naive_refusals/trap_count:.1%}")
    print(f"Hybrid CRAG         {hybrid_hits/real_count:.1%}       {hybrid_refusals/trap_count:.1%}")


if __name__ == "__main__":
    main()
