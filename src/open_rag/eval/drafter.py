"""LLM-assisted golden dataset question drafter (always marked ``status="draft"``)."""

from __future__ import annotations

import json
import re
from typing import Any

from open_rag.core import ParsedDocument
from open_rag.eval.dataset import compute_dataset_hash, normalize_for_match
from open_rag.eval.matching import corpus_doc_text
from open_rag.eval.types import EvalCase, EvalDataset, Evidence
from open_rag.interfaces.generator import GeneratorProtocol

__all__ = ["draft_dataset"]

_MAX_DOC_CHARS = 12000
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)

_SYSTEM_PROMPT = (
    "You draft retrieval evaluation questions from a single source document. "
    "Return ONLY valid JSON: an array of objects with keys "
    '"query" (clear user question), "query_class" (one of factual, conceptual, table, code, '
    'multi_hop), and "quote" (an EXACT verbatim substring copied from the document that answers '
    "the question). Never paraphrase quotes. Never include markdown or commentary."
)


def _strip_fences(raw: str) -> str:
    cleaned = raw.strip()
    cleaned = _FENCE_RE.sub("", cleaned).strip()
    # If the model wrapped prose around a JSON array, slice the outermost [...]
    if not cleaned.startswith("["):
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


def _parse_json_items(raw: str) -> list[dict[str, Any]] | None:
    cleaned = _strip_fences(raw)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
        parsed = parsed["items"]
    if not isinstance(parsed, list):
        return None
    return [item for item in parsed if isinstance(item, dict)]


async def draft_dataset(
    parsed_docs: list[ParsedDocument],
    generator: GeneratorProtocol,
    *,
    num_questions_per_doc: int = 2,
    max_docs: int | None = None,
) -> EvalDataset:
    """Draft review-ready ``EvalCase`` rows using ``generator``, verifying every quote verbatim."""
    if not parsed_docs or num_questions_per_doc <= 0:
        return EvalDataset(cases=[], dataset_hash=compute_dataset_hash([]))

    docs = parsed_docs[:max_docs] if max_docs is not None else parsed_docs
    cases: list[EvalCase] = []
    seen_ids: set[str] = set()

    for doc in docs:
        doc_text = corpus_doc_text(doc)
        if not doc_text.strip():
            continue
        snippet = doc_text[:_MAX_DOC_CHARS]
        norm_doc = normalize_for_match(doc_text)
        prompt = (
            f"Document source: {doc.source}\n"
            f"Generate {num_questions_per_doc} evaluation questions as a JSON array.\n\n"
            f"DOCUMENT:\n{snippet}"
        )
        raw = await generator.generate(prompt, system=_SYSTEM_PROMPT, temperature=0.0)
        items = _parse_json_items(raw)
        if items is None:
            retry_prompt = (
                "Your previous output was not valid JSON. Return ONLY a raw JSON array of objects "
                'with keys "query", "query_class", and "quote".\n\n'
                f"DOCUMENT:\n{snippet}"
            )
            raw = await generator.generate(retry_prompt, system=_SYSTEM_PROMPT, temperature=0.0)
            items = _parse_json_items(raw)
        if not items:
            continue

        doc_idx = 0
        for item in items:
            query = item.get("query")
            quote = item.get("quote")
            qclass = item.get("query_class") or "factual"
            if not isinstance(query, str) or not query.strip():
                continue
            if not isinstance(quote, str) or not quote.strip():
                continue
            if not isinstance(qclass, str) or not qclass.strip():
                qclass = "factual"
            # Anti-hallucination gate: keep only quotes verified in source document
            if normalize_for_match(quote) not in norm_doc:
                continue

            doc_idx += 1
            base_id = f"draft-{doc.doc_id[:8]}-{doc_idx}"
            cid = base_id
            suffix = 1
            while cid in seen_ids:
                suffix += 1
                cid = f"{base_id}-{suffix}"
            seen_ids.add(cid)

            cases.append(
                EvalCase(
                    id=cid,
                    query=query.strip(),
                    query_class=qclass.strip(),
                    evidence=[Evidence(source=doc.source, quote=quote.strip())],
                    status="draft",
                )
            )
            if doc_idx >= num_questions_per_doc:
                break

    return EvalDataset(cases=cases, dataset_hash=compute_dataset_hash(cases))
