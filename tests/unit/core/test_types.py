"""Domain model + JSON codec tests for the OpenRAG core.

Covers construction, frozen-immutability, defaults (incl. the load-bearing ``is_complete=False``),
and full JSON round-trip via the cached ``TypeAdapter`` codec (incl. the fragile
``tuple[int,int,int,int]`` spans and ``dict[int, Any]`` page keys). Cross-ref edge-cases.md §4.12.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime
from typing import Any

import pytest

from open_rag.core import ids, types

# ---------------------------------------------------------------------------
# Sample factories (frozen models -> return fresh instances; use replace for variants)
# ---------------------------------------------------------------------------


def _element_metadata() -> types.ElementMetadata:
    return types.ElementMetadata(
        source="doc.md",
        section="Intro",
        heading_path=["Intro"],
        heading_level=1,
        page_number=1,
        line_start=10,
        line_end=20,
        parent_id="h0",
        reading_order_index=0,
        content_layer="body",
        languages=["en"],
        base_dir="ltr",
        ocr_confidence=0.97,
        coordinates=(1.0, 2.0, 3.0, 4.0),
        tags=["foo", "bar"],
        extra={"k": "v"},
    )


def _table_data() -> types.TableData:
    return types.TableData(
        rows=[["a", "b"], ["c", "d"]],
        caption="A table",
        spans=[(0, 0, 1, 1), (1, 0, 2, 2)],
        html="<table/>",
    )


def _element() -> types.Element:
    return types.Element(
        element_id="e1",
        kind="text",
        text="hello",
        level=None,
        metadata=_element_metadata(),
        table=None,
    )


def _element_with_table() -> types.Element:
    return types.Element(
        element_id="e2",
        kind="table",
        text="A table",
        level=2,
        metadata=types.ElementMetadata(source="doc.md"),
        table=_table_data(),
    )


def _parsed_document() -> types.ParsedDocument:
    return types.ParsedDocument(
        doc_id="doc1",
        source="doc.md",
        parser_version="markdown-it-py:0.1",
        elements=[_element()],
        pages={1: {"text": "page one"}},
        toc=[{"title": "Intro", "page": 1}],
        is_complete=True,
        metadata={"author": "nobody"},
        content_hash="rawbyteshash",
    )


def _chunk() -> types.Chunk:
    return types.Chunk(
        chunk_id=ids.chunk_id("sv1", "doc1", "Intro", "abc"),
        doc_id="doc1",
        pos_key=ids.pos_key("doc1", "Intro", 0),
        text="hello world",
        content_hash=ids.content_hash("hello world"),
        strategy="recursive",
        strategy_version="sv1",
        chunk_index=0,
        section="Intro",
        start_char=0,
        end_char=11,
        token_count=2,
        heading_path=["Intro"],
        content_type="text",
        page=1,
        source="doc.md",
        parser_version="markdown-it-py:0.1",
        chunker_version="recursive:0.1",
        metadata={"k": "v"},
    )


def _vector() -> types.Vector:
    return types.Vector(
        chunk_id="c1", values=[0.1, 0.2, 0.3], embed_dims=3, embed_model="nomic-embed-text"
    )


def _record() -> types.Record:
    return types.Record(id="r1", vector=[0.1, 0.2], metadata={"k": "v"})


def _document_record() -> types.DocumentRecord:
    return types.DocumentRecord(
        doc_id="doc1",
        path="/data/doc.md",
        content_hash="rawbyteshash",
        metadata_hash="metahash",
        status="in_progress",
        chunk_ids=["c1"],
        vector_ids=["v1"],
        updated_at="2026-07-31T12:00:00",
    )


def _scored_doc() -> types.ScoredDoc:
    return types.ScoredDoc(chunk_id="c1", score=0.5, payload={"section": "Intro"}, distance=0.1)


def _document_ref() -> types.DocumentRef:
    return types.DocumentRef(
        doc_id="doc1",
        path="/data/doc.md",
        size=1024,
        mtime=1.5,
        ctime=1.4,
        content_hash="rawbyteshash",
        mime="text/markdown",
    )


ALL_MODELS: list[tuple[str, str, Any]] = [
    ("element_metadata", "ElementMetadata", _element_metadata()),
    ("element", "Element", _element()),
    ("table_data", "TableData", _table_data()),
    ("parsed_document", "ParsedDocument", _parsed_document()),
    ("chunk", "Chunk", _chunk()),
    ("vector", "Vector", _vector()),
    ("record", "Record", _record()),
    ("document_record", "DocumentRecord", _document_record()),
    ("scored_doc", "ScoredDoc", _scored_doc()),
    ("document_ref", "DocumentRef", _document_ref()),
]


# ---------------------------------------------------------------------------
# (ii) Base models: construction + defaults + frozen
# ---------------------------------------------------------------------------


def test_element_metadata_defaults() -> None:
    m = types.ElementMetadata(source="s")
    assert m.source == "s"
    assert m.tags == []
    assert m.heading_path == []
    assert m.languages == []
    assert m.extra == {}
    assert m.section is None
    assert m.coordinates is None
    assert m.ocr_confidence is None


def test_element_metadata_source_required() -> None:
    with pytest.raises(TypeError):
        types.ElementMetadata()  # type: ignore[call-arg]


def test_element_construction() -> None:
    e = _element()
    assert e.element_id == "e1"
    assert e.kind == "text"
    assert e.text == "hello"
    assert e.table is None
    assert e.level is None


def test_tabledata_construction() -> None:
    t = _table_data()
    assert t.rows == [["a", "b"], ["c", "d"]]
    assert t.spans == [(0, 0, 1, 1), (1, 0, 2, 2)]
    assert all(isinstance(s, tuple) for s in t.spans)
    assert t.html == "<table/>"


def test_parseddocument_empty_is_incomplete() -> None:
    p = types.ParsedDocument(doc_id="d", source="s", parser_version="v", content_hash="h")
    assert p.elements == []
    assert p.is_complete is False
    assert p.metadata == {}


def test_parseddocument_complete_flag() -> None:
    p = types.ParsedDocument(
        doc_id="d", source="s", parser_version="v", content_hash="h", is_complete=True
    )
    assert p.is_complete is True


def test_chunk_construction_full() -> None:
    c = _chunk()
    assert c.chunk_id.startswith("sv1::doc1::")
    assert c.strategy == "recursive"
    assert c.parser_version == "markdown-it-py:0.1"
    assert c.chunker_version == "recursive:0.1"
    assert c.metadata == {"k": "v"}


def test_chunk_defaults() -> None:
    c = types.Chunk(
        chunk_id="c",
        doc_id="d",
        pos_key="d::s::0",
        text="t",
        content_hash="h",
        strategy="recursive",
        strategy_version="sv1",
        chunk_index=0,
    )
    assert c.heading_path == []
    assert c.parser_version == ""
    assert c.chunker_version == ""
    assert c.metadata == {}
    assert c.section is None


def test_vector_construction() -> None:
    v = _vector()
    assert v.values == [0.1, 0.2, 0.3]
    assert v.embed_dims == 3
    assert v.embed_model == "nomic-embed-text"


def test_record_construction() -> None:
    r = _record()
    assert r.id == "r1"
    assert r.vector == [0.1, 0.2]
    assert r.metadata == {"k": "v"}


def test_documentrecord_construction() -> None:
    dr = _document_record()
    assert dr.status == "in_progress"
    assert dr.chunk_ids == ["c1"]
    assert dr.updated_at == "2026-07-31T12:00:00"


def test_scoreddoc_defaults() -> None:
    s = types.ScoredDoc(chunk_id="c", score=0.5)
    assert s.payload == {}
    assert s.distance is None


def test_documentref_construction() -> None:
    d = _document_ref()
    assert d.mime == "text/markdown"
    assert d.size == 1024


def test_documentref_mime_optional() -> None:
    d = types.DocumentRef(doc_id="d", path="/p", size=1, mtime=1.0, ctime=1.0, content_hash="h")
    assert d.mime is None


_ALL_MODEL_INSTANCES = [obj for _, _, obj in ALL_MODELS]


@pytest.mark.parametrize("obj", _ALL_MODEL_INSTANCES, ids=[name for name, _, _ in ALL_MODELS])
def test_all_models_frozen(obj: object) -> None:
    # setattr on any existing field must fail on a frozen dataclass.
    first = dataclasses.fields(obj)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(obj, first, getattr(obj, first))
    # But dataclasses.replace (which builds a new instance) must work.
    dataclasses.replace(obj, **{first: getattr(obj, first)})


# ---------------------------------------------------------------------------
# (iii) JSON codec (cached TypeAdapter)
# ---------------------------------------------------------------------------


def test_roundtrip_element() -> None:
    e = _element()
    s = types.to_json(e, types.Element)
    e2 = types.from_json(types.Element, s)
    assert e2 == e


@pytest.mark.parametrize(
    "model_cls, obj",
    [(cls, obj) for _, cls, obj in ALL_MODELS],
    ids=[name for name, _, _ in ALL_MODELS],
)
def test_roundtrip_all_models(model_cls: type, obj: object) -> None:
    s = types.to_json(obj, model_cls)
    back = types.from_json(model_cls, s)
    assert back == obj


def test_roundtrip_nested_parseddocument() -> None:
    p = dataclasses.replace(
        _parsed_document(),
        elements=[_element_with_table()],
        is_complete=True,
    )
    s = types.to_json(p, types.ParsedDocument)
    p2 = types.from_json(types.ParsedDocument, s)
    assert p2 == p
    assert p2.elements[0].table is not None
    assert p2.elements[0].table == _table_data()


def test_tabledata_spans_roundtrip_tuple() -> None:
    t = _table_data()
    s = types.to_json(t, types.TableData)
    t2 = types.from_json(types.TableData, s)
    assert t2 == t
    # Regression guard: spans must come back as tuples, not lists.
    assert isinstance(t2.spans[0], tuple)
    assert t2.spans[0] == (0, 0, 1, 1)


def test_roundtrip_unicode_emoji() -> None:
    e = types.Element(
        element_id="e", kind="text", text="日本語 😀 🇯🇵", metadata=types.ElementMetadata(source="s")
    )
    s = types.to_json(e, types.Element)
    e2 = types.from_json(types.Element, s)
    assert e2 == e
    assert e2.text == "日本語 😀 🇯🇵"


def test_datetime_serialization() -> None:
    dr = _document_record()
    s = types.to_json(dr, types.DocumentRecord)
    dr2 = types.from_json(types.DocumentRecord, s)
    assert dr2 == dr
    # updated_at round-trips as an ISO-8601 string that datetime.fromisoformat accepts.
    assert datetime.fromisoformat(dr2.updated_at) == datetime.fromisoformat(dr.updated_at)


def test_roundtrip_empty_parseddocument() -> None:
    p = types.ParsedDocument(doc_id="d", source="s", parser_version="v", content_hash="h")
    s = types.to_json(p, types.ParsedDocument)
    p2 = types.from_json(types.ParsedDocument, s)
    assert p2 == p
    assert p2.elements == []
    assert p2.is_complete is False


def test_roundtrip_empty_tabledata() -> None:
    t = types.TableData()
    s = types.to_json(t, types.TableData)
    t2 = types.from_json(types.TableData, s)
    assert t2 == t
    assert t2.rows == []
    assert t2.spans == []


def test_roundtrip_empty_chunk_list() -> None:
    s = types.to_json([], list[types.Chunk])
    back = types.from_json(list[types.Chunk], s)
    assert back == []


def test_roundtrip_pages_dict_int_keys() -> None:
    p = types.ParsedDocument(
        doc_id="d",
        source="s",
        parser_version="v",
        content_hash="h",
        pages={1: {"text": "a"}, 2: {"text": "b"}},
    )
    s = types.to_json(p, types.ParsedDocument)
    p2 = types.from_json(types.ParsedDocument, s)
    assert p2 == p
    # JSON object keys are strings; pydantic must coerce them back to int.
    assert all(isinstance(k, int) for k in p2.pages)  # type: ignore[union-attr]


def test_record_literal_status_hint_only() -> None:
    # Literal is a type-hint only; stdlib dataclasses don't validate it at runtime (mypy enforces).
    dr = _document_record()
    s = types.to_json(dr, types.DocumentRecord)
    dr2 = types.from_json(types.DocumentRecord, s)
    assert dr2.status == "in_progress"
    assert dr2 == dr


def test_codec_adapter_is_cached() -> None:
    a1 = types._adapter(types.Chunk)
    a2 = types._adapter(types.Chunk)
    assert a1 is a2
