"""Unit tests for ``DefaultMetadataExtractor`` (M6; edges 3.1–3.4 + registration)."""

from __future__ import annotations

from open_rag.config.models import DefaultMetadataConfig
from open_rag.core import Element, ElementMetadata, ParsedDocument
from open_rag.metadata.default import DefaultMetadataExtractor
from open_rag.registry.registry import default_registry


def _parsed(
    metadata: dict | None = None,
    elements: list[Element] | None = None,
    pages: dict[int, object] | None = None,
    doc_id: str = "d1",
    source: str = "/d1.txt",
) -> ParsedDocument:
    return ParsedDocument(
        doc_id=doc_id,
        source=source,
        parser_version="p:0.1",
        content_hash="x",
        elements=elements or [],
        pages=pages,
        is_complete=True,
        metadata=metadata or {},
    )


def _element(
    kind: str,
    text: str,
    section: str | None = None,
    page: int | None = None,
    level: int | None = None,
    meta_level: int | None = None,
) -> Element:
    return Element(
        element_id=f"e{len(text)}",
        kind=kind,  # type: ignore[arg-type]
        text=text,
        metadata=ElementMetadata(
            source="/d1.txt", section=section, page_number=page, heading_level=meta_level
        ),
        level=level,
    )


# --- Edge 3.1: missing fields → minimal well-formed dict, never None ---


def test_metadata_missing_fields() -> None:
    out = DefaultMetadataExtractor(DefaultMetadataConfig()).extract(_parsed())
    assert out == {"doc_id": "d1", "source": "/d1.txt", "filename": "d1.txt"}
    assert not any(v is None for v in out.values())


# --- Edge 3.2: reserved-key collisions resolved deterministically ---


def test_metadata_duplicate_ids() -> None:
    parsed = _parsed(
        metadata={"source": "evil", "doc_id": "other", "title": "t", "tags": ["a", "c"]}
    )
    extractor = DefaultMetadataExtractor(DefaultMetadataConfig(tags=["a", "a", "b"]))
    out = extractor.extract(parsed)
    assert out["doc_id"] == "d1"  # derived wins, parser collision dropped
    assert out["source"] == "/d1.txt"  # parser's "evil" source dropped
    assert out["title"] == "t"  # non-reserved parser key passes through
    assert out["tags"] == ["a", "b", "c"]  # dedup, config first, first-seen order


# --- Edge 3.3: None / empty values handled, no crash ---


def test_metadata_none_values() -> None:
    parsed = _parsed(metadata={"title": None, "tags": None, "date": ""})
    parsed.elements.append(
        Element(
            element_id="e0",
            kind="text",
            text="body",
            metadata=ElementMetadata(source="/d1.txt", section=None, page_number=None),
        )
    )
    out = DefaultMetadataExtractor(DefaultMetadataConfig()).extract(parsed)  # must not raise
    assert "title" not in out
    assert "tags" not in out
    assert out["date"] == ""  # explicit empty passes through (parser set it)
    assert "sections" not in out  # section=None contributes nothing
    assert not any(v is None for v in out.values())


# --- Edge 3.4: idempotent + deterministic across instances ---


def test_metadata_idempotent() -> None:
    elements = [
        _element("heading", "Intro", section="Intro", level=1),
        _element("text", "body text", section="Intro"),
        _element("heading", "Details", section="Details", level=2),
        _element("code", "print(1)", section="Details"),
    ]
    parsed = _parsed(
        metadata={"title": "t", "date": "2026-01-01"}, elements=elements, pages={1: {}, 2: {}}
    )
    extractor = DefaultMetadataExtractor(DefaultMetadataConfig(tags=["t1"]))
    first = extractor.extract(parsed)
    assert first == extractor.extract(parsed)
    rebuilt = DefaultMetadataExtractor(DefaultMetadataConfig(tags=["t1"]))
    assert first == rebuilt.extract(parsed)


# --- Structural derivation ---


def test_derives_sections_headings_and_num_pages() -> None:
    elements = [
        _element("heading", "Intro", section="Intro", level=1),
        _element("text", "a", section="Intro"),
        _element("heading", "Intro", section="Intro", level=1),  # duplicate section
        _element("heading", "Sub", section="Intro > Sub", level=None, meta_level=3),
        _element("text", "b", section="Intro > Sub", page=3),
    ]
    out = DefaultMetadataExtractor(DefaultMetadataConfig()).extract(
        _parsed(elements=elements, pages={1: {}, 2: {}, 3: {}})
    )
    assert out["sections"] == ["Intro", "Intro > Sub"]  # document order, unique
    assert out["headings"] == [
        {"level": 1, "text": "Intro"},
        {"level": 1, "text": "Intro"},
        {"level": 3, "text": "Sub"},  # el.level None → metadata.heading_level fallback
    ]
    assert out["num_pages"] == 3


def test_derives_num_pages_from_page_number_when_pages_none() -> None:
    elements = [_element("text", "a", page=2), _element("text", "b", page=5)]
    out = DefaultMetadataExtractor(DefaultMetadataConfig()).extract(_parsed(elements=elements))
    assert out["num_pages"] == 5  # max page_number, not count


def test_uses_config_tags() -> None:
    out = DefaultMetadataExtractor(DefaultMetadataConfig(tags=["x"])).extract(_parsed())
    assert out["tags"] == ["x"]
    assert "tags" not in DefaultMetadataExtractor(DefaultMetadataConfig()).extract(_parsed())


# --- Registration (always-run; zero third-party deps) ---


def test_default_registered_on_default_registry() -> None:
    assert "default" in default_registry.names("metadata")


def test_default_exposes_config_model() -> None:
    assert DefaultMetadataExtractor.__config_model__ is DefaultMetadataConfig


def test_build_default_from_raw_config() -> None:
    extractor = default_registry.build("metadata", "default", {"type": "default"})
    assert isinstance(extractor, DefaultMetadataExtractor)
    assert extractor.extractor_version == "default-meta:0.1"


def test_build_default_with_tags() -> None:
    extractor = default_registry.build("metadata", "default", {"type": "default", "tags": ["a"]})
    assert isinstance(extractor, DefaultMetadataExtractor)
