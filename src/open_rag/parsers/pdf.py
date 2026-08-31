"""PDF parser (M5b, Decision A1: Docling-first, MIT-only).

Registered as ``parser: pdf``. Docling imports are lazy (inside ``__init__``) so the
module — and therefore ``@register`` — loads in the docling-free skeleton install;
constructing ``PDFParser`` without the ``[parsers]`` extra raises an ``ImportError``
with the install hint.

Edge cases owned (docs/phase-1/edge-cases.md §2): corrupt input (2.2) and
password-protected (2.6) raise typed errors from ``open_rag.parsers.errors``; scanned
pages go through OCR (2.7); reading order (2.8), tables (2.9), footnotes (2.10) come
from docling's document model; determinism (2.15) is the same-bytes/same-config ->
same-``to_json`` contract. Empty PDF raises ``EmptyDocumentError``.

``parser_version`` embeds the docling version and every conversion-affecting config
bit, so a config change invalidates downstream caches the way the version bump did
for markdown.
"""

from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING, TypeGuard

from pydantic import BaseModel

from open_rag.config.models import PdfParserConfig
from open_rag.core import DocumentRef, ParsedDocument
from open_rag.interfaces.parser import Parser
from open_rag.registry.registry import register

if TYPE_CHECKING:  # typing only — no docling import at module level (M5b lazy-import rule)
    from docling.document_converter import DocumentConverter
    from docling_core.types.doc.items.node import NodeItem
    from docling_core.types.doc.items.text import TextItem

    from open_rag.core import Element

__all__ = ["PDFParser"]

_MISSING = (
    "PDFParser requires docling — install with: pip install 'open-rag[parsers]' "
    "(pulls torch; ~GBs of model deps)"
)


def _docling_version() -> str:
    try:
        import docling

        return docling.__version__
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(_MISSING) from exc


@register("parser", "pdf", config_model=PdfParserConfig)
class PDFParser(Parser):
    """Docling-backed PDF parser."""

    __config_model__: type[BaseModel] = PdfParserConfig

    def __init__(self, cfg: PdfParserConfig) -> None:
        self._cfg = cfg
        self._converter = self._build_converter(cfg)
        self._version = (
            f"docling:{_docling_version()}"
            f":O={int(cfg.ocr_enabled)}"
            f":T={cfg.table_mode if cfg.table_structure else 'off'}"
        )

    @staticmethod
    def _build_converter(cfg: PdfParserConfig) -> DocumentConverter:
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import (
                PdfPipelineOptions,
                TableFormerMode,
                TableStructureOptions,
            )
            from docling.document_converter import DocumentConverter, PdfFormatOption
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(_MISSING) from exc

        mode = TableFormerMode.ACCURATE if cfg.table_mode == "accurate" else TableFormerMode.FAST
        options = PdfPipelineOptions(
            do_ocr=cfg.ocr_enabled,
            do_table_structure=cfg.table_structure,
            table_structure_options=TableStructureOptions(mode=mode),
        )
        return DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
        )

    @property
    def parser_version(self) -> str:
        return self._version

    def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument:
        from docling.datamodel.base_models import ConversionStatus
        from docling_core.types.io import DocumentStream

        from open_rag.parsers.errors import (
            CorruptDocumentError,
            EmptyDocumentError,
            PasswordProtectedError,
        )

        # Docling reports encrypted PDFs as generically "not valid" (no password token in
        # the error), so sniff the /Encrypt trailer marker before converting. A content
        # stream containing the literal string would false-positive, but that still fails
        # as a typed error — and Phase 1 has no credential plumbing, so any encrypted
        # file is unparseable regardless.
        if b"/Encrypt" in raw:
            raise PasswordProtectedError(f"{ref.path}: encrypted or password-protected PDF")

        try:
            result = self._converter.convert(DocumentStream(name=ref.path, stream=BytesIO(raw)))
        except Exception as exc:
            if _looks_encrypted(exc):
                raise PasswordProtectedError(
                    f"{ref.path}: password-protected or encrypted PDF"
                ) from exc
            raise CorruptDocumentError(f"{ref.path}: not a readable PDF: {exc}") from exc

        if result.status != ConversionStatus.SUCCESS:
            message = "; ".join(e.error_message for e in result.errors) or str(result.status)
            if _looks_encrypted_text(message):
                raise PasswordProtectedError(f"{ref.path}: {message}")
            raise CorruptDocumentError(f"{ref.path}: conversion failed: {message}")

        elements: list[Element] = []
        for item, _level in result.document.iterate_items():
            if _is_textual(item) and item.text.strip():
                elements.append(_to_element(item, idx=len(elements)))
        if not elements:
            raise EmptyDocumentError(
                f"{ref.path}: parsed successfully but contains no extractable content"
            )

        pages = {
            int(page_no): {"width": page.size.width, "height": page.size.height}
            for page_no, page in result.document.pages.items()
        }
        return ParsedDocument(
            doc_id=ref.doc_id,
            source=ref.path,
            parser_version=self._version,
            content_hash=ref.content_hash,
            elements=elements,
            pages=pages or None,
            is_complete=True,
            metadata={"num_pages": len(pages)},
        )


def _looks_encrypted(exc: Exception) -> bool:
    return _looks_encrypted_text(f"{type(exc).__name__}: {exc}")


def _looks_encrypted_text(message: str) -> bool:
    lowered = message.lower()
    return "password" in lowered or "encrypted" in lowered or "decrypt" in lowered


def _is_textual(item: NodeItem) -> TypeGuard[TextItem]:
    """Narrow an ``iterate_items`` node to a text-bearing item (tables come later, 2.9)."""
    from docling_core.types.doc.items.text import TextItem

    return isinstance(item, TextItem)


def _to_element(item: TextItem, idx: int) -> Element:
    """Map a docling text item to an ``Element`` (lazy import keeps module light)."""
    from docling_core.types.doc.labels import DocItemLabel

    from open_rag.core import Element, ElementMetadata

    prov = item.prov[0] if item.prov else None
    coordinates: tuple[float, float, float, float] | None = None
    if prov is not None and prov.bbox is not None:
        bbox = prov.bbox
        coordinates = (
            float(bbox.l),
            float(bbox.t),
            float(bbox.r),
            float(bbox.b),
        )

    kind_map = {
        DocItemLabel.TITLE: "heading",
        DocItemLabel.SECTION_HEADER: "heading",
        DocItemLabel.LIST_ITEM: "list",
        DocItemLabel.CODE: "code",
    }
    kind = kind_map.get(item.label, "text")
    return Element(
        element_id=f"e{idx}",
        kind=kind,  # type: ignore[arg-type]
        text=item.text,
        level=1 if kind == "heading" else None,
        metadata=ElementMetadata(
            source="pdf",
            page_number=prov.page_no if prov else None,
            coordinates=coordinates,
            reading_order_index=idx,
            content_layer=str(item.content_layer),
        ),
    )
