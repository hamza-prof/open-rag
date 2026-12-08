"""Unit tests for LLM-assisted golden dataset question drafter."""

from __future__ import annotations

from open_rag.core import Element, ElementMetadata, ParsedDocument
from open_rag.eval.drafter import draft_dataset
from open_rag.interfaces.generator import ChatMessage, Generator


class _ScriptedGenerator(Generator):
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    @property
    def model_version(self) -> str:
        return "scripted:0.1"

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        return await self.generate(messages[-1].content)


def _parsed(doc_id: str, source: str, text: str) -> ParsedDocument:
    return ParsedDocument(
        doc_id=doc_id,
        source=source,
        parser_version="md:0.1",
        content_hash=f"h-{doc_id}",
        elements=[
            Element(
                element_id="e0",
                kind="text",
                text=text,
                metadata=ElementMetadata(source=source),
            )
        ],
        is_complete=True,
    )


async def test_drafter_parses_fenced_json_drops_hallucinations_and_stamps_draft() -> None:
    doc = _parsed(
        "doc123456",
        "/docs/guide.md",
        "OpenRAG uses Qdrant by default. Incremental sync hashes raw bytes.",
    )
    gen = _ScriptedGenerator(
        [
            "```json\n"
            "[\n"
            '  {"query": "Which store is default?", "query_class": "factual", '
            '"quote": "OpenRAG uses Qdrant by default."},\n'
            '  {"query": "Hallucinated?", "query_class": "factual", '
            '"quote": "This quote does not appear anywhere."}\n'
            "]\n"
            "```"
        ]
    )
    ds = await draft_dataset([doc], gen, num_questions_per_doc=2)
    assert len(ds.cases) == 1
    case = ds.cases[0]
    assert case.status == "draft"
    assert case.query == "Which store is default?"
    assert case.query_class == "factual"
    assert case.evidence[0].source == "/docs/guide.md"
    assert case.evidence[0].quote == "OpenRAG uses Qdrant by default."


async def test_drafter_retries_once_on_invalid_json_and_handles_empty_docs() -> None:
    assert (await draft_dataset([], _ScriptedGenerator(["[]"]))).cases == []

    doc = _parsed("doc999", "/docs/a.md", "Deterministic chunk IDs use SHA-256.")
    gen = _ScriptedGenerator(
        [
            "Sorry, here is not json!",
            '[{"query": "What hash do chunk IDs use?", "query_class": "factual", '
            '"quote": "Deterministic chunk IDs use SHA-256."}]',
        ]
    )
    ds = await draft_dataset([doc], gen, num_questions_per_doc=1)
    assert gen.calls == 2
    assert len(ds.cases) == 1
