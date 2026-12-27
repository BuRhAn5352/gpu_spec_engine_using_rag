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
REFUSAL_MESSAGE = "Insufficient data in the loaded GPU datasheets to answer this accurately."
GPU_ENTITY_PATTERN = re.compile(
    r"\b(?:GeForce\s+)?RTX(?:\s+PRO)?\s+\d{3,4}(?:\s+Ti)?\b"
    r"|\b(?:AMD\s+)?(?:Instinct\s+)?MI\d{3,4}(?:X|[A-Z])?(?:\s+Ultra)?\b",
    re.IGNORECASE,
)
METRIC_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("TGP", ("tgp", "total graphics power")),
    ("CUDA cores", ("cuda cores", "cuda core")),
    ("L2 cache", ("l2 cache", "l2 cache size")),
    ("memory", ("memory", "vram", "gddr", "memory bus", "memory bandwidth")),
    ("Tensor Cores", ("tensor core",)),
)


class EmptyModelResponseError(RuntimeError):
    """Raised only after the synthesis model repeatedly returns no usable text."""


class RAGState(TypedDict):
    question: str
    sub_queries: list[str]
    retrieved_documents: list[dict[str, object]]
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


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _gpu_entities(question: str) -> list[str]:
    """Extract named GPU products so comparison coverage cannot be dropped."""
    entities: list[str] = []
    for match in GPU_ENTITY_PATTERN.finditer(question):
        entity = match.group(0).strip()
        if _normalize(entity) not in {_normalize(item) for item in entities}:
            entities.append(entity)
    return entities


def _requested_metrics(question: str) -> list[str]:
    normalized = _normalize(question)
    return [name for name, aliases in METRIC_ALIASES if any(alias in normalized for alias in aliases)]


def _comparison_queries(question: str, model_queries: list[str]) -> list[str]:
    """Guarantee entity and metric coverage when a model decomposer omits terms."""
    entities = _gpu_entities(question)
    metrics = _requested_metrics(question)
    
    if len(entities) < 2:
        return model_queries[:3] or [question]
    
    metric_text = " ".join(metrics) or "specifications"
    per_entity = [f"{entity} {metric_text}" for entity in entities[:2]]
    comparison = f"{' vs '.join(entities[:2])} comparison {metric_text}"
    return [*per_entity, comparison]


def _evidence_indices(documents: list[dict[str, object]], question: str) -> set[int]:
    """Keep retrieved table fragments for every requested metric.

    PDF table headers often occur on one page while TGP/cache rows continue on
    the next page. The continuation may not repeat GPU names, so an LLM grader
    must not be allowed to remove it simply because entity labels are absent.
    """
    metrics = _requested_metrics(question)
    entities = _gpu_entities(question)
    normalized = [_normalize(str(document["content"])) for document in documents]
    protected: set[int] = set()
    for index, content in enumerate(normalized):
        has_metric = any(_normalize(metric) in content for metric in metrics)
        has_entity = any(_normalize(entity) in content for entity in entities)
        if has_metric or has_entity:
            protected.add(index)
    return protected


def _invoke_with_retry(llm: ChatOpenAI, prompt: str, *, retry_empty: bool = False) -> str:
    """Retry only Cloudflare rate-limit and transient server responses."""
    for attempt in range(3):
        try:
            result = _text(llm.invoke(prompt))
            if retry_empty and not result.strip():
                raise EmptyModelResponseError("Cloudflare returned an empty synthesis response")
            return result
        except Exception as error:
            status = _status_code(error)
            transient = isinstance(error, EmptyModelResponseError) or status == 429 or (status is not None and status >= 500)
            if not transient or attempt == 2:
                raise
            time.sleep(0.25 * (2**attempt))
    raise RuntimeError("Cloudflare retry loop unexpectedly exhausted")


def _citations(documents: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{**document, "id": index + 1} for index, document in enumerate(documents)]


def _cited_documents(answer: str, documents: list[dict[str, object]]) -> list[dict[str, object]]:
    """Expose only source chunks that the completed answer actually cites."""
    cited_pages = {
        (source, int(page))
        for source, page in re.findall(r"\[([^\]]+\.pdf),\s*p\.\s*(\d+)\]", answer)
    }
    selected: list[dict[str, object]] = []
    seen: set[tuple[str, int]] = set()
    for document in documents:
        key = (str(document["source_file"]), int(document["page"]))
        if key in cited_pages and key not in seen:
            selected.append(document)
            seen.add(key)
    return selected


def build_graph() -> object:
    if not account_id or not api_key:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be set in .env.")
    
    retriever = HybridRetriever()
    
    fast_llm = ChatOpenAI(model=FAST_MODEL, temperature=0, max_tokens=300, base_url=base_url, api_key=api_key)
    answer_llm = ChatOpenAI(model=ANSWER_MODEL, temperature=0, max_tokens=1200, base_url=base_url, api_key=api_key)

    def decompose_query(state: RAGState) -> dict[str, object]:
        # Product comparisons have a reliable deterministic decomposition. This
        # avoids paying for an LLM call whose output would be overridden anyway.
        if len(_gpu_entities(state["question"])) >= 2:
            
            queries = _comparison_queries(state["question"], [])
            return {"sub_queries": queries, "trace_steps": state["trace_steps"] + [f"Decomposed ({len(queries)} sub-queries)"]}
        
        prompt = f"""Classify and decompose this GPU hardware question for retrieval. Return JSON only:
        {{"sub_queries":["query one", "query two"]}}
        Use one query for a simple question; use 2 or 3 short entity-balanced queries for comparisons or multi-part questions. 
        Include model names and requested metrics in each relevant query.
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
        return {"documents": docs, "retrieved_documents": docs, "citations": _citations(docs), 
                "trace_steps": state["trace_steps"] + [f"Hybrid RRF ({len(docs)} chunks)"]}

    def grade_documents(state: RAGState) -> dict[str, object]:
        documents = state["documents"]
        if not documents:
            return {"grade": "FAIL", "trace_steps": state["trace_steps"] + ["Batch Graded (0/0 kept)"]}
        entities = _gpu_entities(state["question"])
        normalized_documents = [_normalize(str(document["content"])) for document in documents]
        missing_entities = [entity for entity in entities if not any(_normalize(entity) in document for document in normalized_documents)]
        if missing_entities:
            return {
                "documents": [],
                "citations": [],
                "grade": "FAIL",
                "trace_steps": state["trace_steps"] + [f"Entity Coverage: missing {', '.join(missing_entities)}", "Batch Graded (0/0 kept)"],
            }
        context = "\n\n".join(f"INDEX {index}\n{document['content']}" for index, document in enumerate(documents))
        
        prompt = f"""You are a precise GPU datasheet relevance filter. In one response return JSON only:
        {{"relevant_indices":[0,2]}}
        Keep an index only if its chunk contains facts useful for answering at least one part of the question.
        Do not require every comparison entity to occur in every chunk.
        Question: {state['question']}
        Chunks:\n{context[:18000]}"""
        
        try:
            payload = _json_payload(_invoke_with_retry(fast_llm, prompt))
            indices = payload.get("relevant_indices", []) if isinstance(payload, dict) else []
            valid = sorted({index for index in indices if isinstance(index, int) and 0 <= index < len(documents)})
            # Preserve table continuation pages (e.g. cache/TGP rows) even
            # where the GPU names were printed only in the previous page's
            # table header.
            protected = _evidence_indices(documents, state["question"])
            kept = [documents[index] for index in sorted(set(valid) | protected)]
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
            return {"generation": REFUSAL_MESSAGE, "trace_steps": state["trace_steps"] + ["Refused (no relevant chunks)"]}
        
        context = "\n\n".join(f"[{doc['source_file']}, p. {doc['page']}]\n{doc['content']}" for doc in state["documents"])
        
        prompt = f"""Answer using ONLY this datasheet context. Be concise and technical.
        For a comparison, use a Markdown table with one row per requested metric. 
        Include each value only when the context supports it and cite that value once as [filename.pdf, p. X]. 
        If a requested metric is absent, write exactly "Not specified in datasheets" for that cell.
        Never invent data or cite a source that is not in the context.

Question: {state['question']}

Context:\n{context}"""

        try:
            answer = _invoke_with_retry(answer_llm, prompt, retry_empty=True).strip()
        except EmptyModelResponseError:
            # Some Workers AI responses can be whitespace-only on long prompts
            # Retry once with the same evidence and a compact instruction, not
            # with a fabricated local answer or a different model
            compact_prompt = f"""Use only this context to answer the question in a Markdown table. 
            Cite every reported value as [filename.pdf, p. X]. Write Not specified in datasheets when unsupported.
            Question: {state['question']}
            Context:\n{context}"""
            answer = _invoke_with_retry(answer_llm, compact_prompt, retry_empty=True).strip()
        return {
            "generation": answer,
            "citations": _citations(_cited_documents(answer, state["documents"])),
            "trace_steps": state["trace_steps"] + ["Synthesized (Qwen 27B)"],
        }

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
    initial: RAGState = {"question": question, "sub_queries": [], "retrieved_documents": [], "documents": [], "grade": "", "retry_count": 0, "generation": "", "citations": [], "trace_steps": []}
    return dict(app.invoke(initial))
