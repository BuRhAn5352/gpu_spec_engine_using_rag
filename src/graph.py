"""Low-latency self-correcting graph for grounded GPU specification answers."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from src.retriever import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
api_token = os.getenv("CLOUDFLARE_API_TOKEN")
base_url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"
api_key = api_token
FAST_MODEL = "@cf/meta/llama-3.1-8b-instruct-fp8-fast"
ANSWER_MODEL = "@cf/qwen/qwen3.8-27b"


class RAGState(TypedDict):
    question: str
    sub_queries: list[str]
    documents: list[dict[str, object]]
    grade: str
    retry_count: int
    generation: str
    citations: list[dict[str, object]]
    trace_steps: list[str]


def _text(response: object) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        return "".join(str(item.get("text", item)) if isinstance(item, dict) else str(item) for item in content)
    return str(content)


def _json_payload(text: str) -> object:
    """Extract model JSON safely, tolerating reasoning and Markdown wrappers."""
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean, flags=re.IGNORECASE).strip()
    starts = [position for position in (clean.find("{"), clean.find("[")) if position >= 0]
    if not starts:
        raise ValueError("No JSON payload returned")
    start = min(starts)
    end = clean.rfind("}" if clean[start] == "{" else "]")
    if end < start:
        raise ValueError("Incomplete JSON payload returned")
    return json.loads(clean[start : end + 1])


def _status_code(error: Exception) -> int | None:
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else None


def _invoke_with_retry(llm: ChatOpenAI, prompt: str) -> str:
    """Retry only Cloudflare rate-limit and transient server responses."""
    for attempt in range(3):
        try:
            return _text(llm.invoke(prompt))
        except Exception as error:
            status = _status_code(error)
            transient = status == 429 or (status is not None and status >= 500)
            if not transient or attempt == 2:
                raise
            time.sleep(0.25 * (2**attempt))
    raise RuntimeError("Cloudflare retry loop unexpectedly exhausted")


def _citations(documents: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{**document, "id": index + 1} for index, document in enumerate(documents)]


def build_graph() -> object:
    if not account_id or not api_key:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be set in .env.")
    retriever = HybridRetriever()
    fast_llm = ChatOpenAI(model=FAST_MODEL, temperature=0, max_tokens=300, base_url=base_url, api_key=api_key)
    answer_llm = ChatOpenAI(model=ANSWER_MODEL, temperature=0, max_tokens=1200, base_url=base_url, api_key=api_key)

    def decompose_query(state: RAGState) -> dict[str, object]:
        prompt = f"""Classify and decompose this GPU hardware question for retrieval. Return JSON only:
{{"sub_queries":["query one", "query two"]}}
Use one query for a simple question; use 2 or 3 short entity-balanced queries for comparisons or multi-part questions. Include model names and requested metrics in each relevant query.
Question: {state['question']}"""
        try:
            payload = _json_payload(_invoke_with_retry(fast_llm, prompt))
            candidates = payload.get("sub_queries", []) if isinstance(payload, dict) else []
            queries = [str(query).strip() for query in candidates if str(query).strip()][:3]
        except (ValueError, TypeError, json.JSONDecodeError):
            queries = []
        queries = queries or [state["question"]]
        return {"sub_queries": queries, "trace_steps": state["trace_steps"] + [f"Decomposed ({len(queries)} sub-queries)"]}

    def retrieve(state: RAGState) -> dict[str, object]:
        docs = [chunk.model_dump() for chunk in retriever.search_multi(state["sub_queries"], per_query=4, top_k=6)]
        return {"documents": docs, "citations": _citations(docs), "trace_steps": state["trace_steps"] + [f"Hybrid RRF ({len(docs)} chunks)"]}

    def grade_documents(state: RAGState) -> dict[str, object]:
        documents = state["documents"]
        if not documents:
            return {"grade": "FAIL", "trace_steps": state["trace_steps"] + ["Batch Graded (0/0 kept)"]}
        context = "\n\n".join(f"INDEX {index}\n{document['content']}" for index, document in enumerate(documents))
        prompt = f"""You are a precise GPU datasheet relevance filter. In one response return JSON only:
{{"relevant_indices":[0,2]}}
Keep an index only if its chunk contains facts useful for answering at least one part of the question. Do not require every comparison entity to occur in every chunk.
Question: {state['question']}
Chunks:\n{context[:18000]}"""
        try:
            payload = _json_payload(_invoke_with_retry(fast_llm, prompt))
            indices = payload.get("relevant_indices", []) if isinstance(payload, dict) else []
            valid = sorted({index for index in indices if isinstance(index, int) and 0 <= index < len(documents)})
            kept = [documents[index] for index in valid]
        except (ValueError, TypeError, json.JSONDecodeError):
            kept = documents
        grade = "PASS" if kept else "FAIL"
        return {"documents": kept, "citations": _citations(kept), "grade": grade, "trace_steps": state["trace_steps"] + [f"Batch Graded ({len(kept)}/{len(documents)} kept)"]}

    def rewrite_query(state: RAGState) -> dict[str, object]:
        prompt = f"""Rewrite this GPU hardware request as one compact, exact datasheet retrieval query. Preserve all named entities and requested metrics. Return plain text only.
Question: {state['question']}"""
        rewritten = _invoke_with_retry(fast_llm, prompt).strip().strip('"')
        return {"question": rewritten or state["question"], "retry_count": state["retry_count"] + 1, "trace_steps": state["trace_steps"] + ["Query Rewritten"]}

    def generate(state: RAGState) -> dict[str, object]:
        if state["grade"] == "FAIL":
            return {"generation": "Insufficient data in the loaded GPU datasheets to answer this accurately.", "trace_steps": state["trace_steps"] + ["Refused (no relevant chunks)"]}
        context = "\n\n".join(f"[{doc['source_file']}, p. {doc['page']}]\n{doc['content']}" for doc in state["documents"])
        prompt = f"""Answer using ONLY this datasheet context. Be concise and technical.
For Markdown comparison tables: cite each cell at most once as [filename.pdf, p. X]; do not repeat an identical citation twice in a row; cite a cell only when its value comes from a page different from its row or column header. For any individual metric absent from context, write exactly "Not specified in datasheets" and still answer all supported metrics. Never invent data.
Question: {state['question']}
Context:\n{context}"""
        return {"generation": _invoke_with_retry(answer_llm, prompt).strip(), "trace_steps": state["trace_steps"] + ["Synthesized (Qwen 27B)"]}

    def route(state: RAGState) -> Literal["rewrite_query", "generate"]:
        return "rewrite_query" if state["grade"] == "FAIL" and state["retry_count"] < 1 else "generate"

    workflow = StateGraph(RAGState)
    workflow.add_node("decompose_query", decompose_query)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("generate", generate)
    workflow.add_edge(START, "decompose_query")
    workflow.add_edge("decompose_query", "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges("grade_documents", route)
    workflow.add_edge("rewrite_query", "decompose_query")
    workflow.add_edge("generate", END)
    return workflow.compile()


def answer_question(question: str) -> dict[str, object]:
    app = build_graph()
    initial: RAGState = {"question": question, "sub_queries": [], "documents": [], "grade": "", "retry_count": 0, "generation": "", "citations": [], "trace_steps": []}
    return dict(app.invoke(initial))
