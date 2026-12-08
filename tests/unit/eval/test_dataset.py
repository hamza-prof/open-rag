"""Unit tests for golden dataset loading, filtering, normalization, and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from open_rag.eval.dataset import (
    DatasetError,
    filter_dataset,
    load_dataset,
    normalize_for_match,
    resolve_doc_source,
    save_dataset,
    validate_dataset,
)
from open_rag.eval.types import EvalCase, EvalDataset, Evidence


def test_save_and_load_dataset_round_trip_and_hash(tmp_path: Path) -> None:
    ds = EvalDataset(
        cases=[
            EvalCase(
                id="c1",
                query="What is OpenRAG?",
                query_class="factual",
                evidence=[
                    Evidence(source="docs/readme.md", quote="OpenRAG is an ingestion engine.")
                ],
                status="reviewed",
                notes="verified",
            ),
            EvalCase(
                id="c2",
                query="Which DB is default?",
                query_class="factual",
                evidence=[Evidence(source="docs/arch.md", quote=None)],
                status="draft",
            ),
        ],
        dataset_hash="ignored-on-save",
    )
    out_file = tmp_path / "golden.jsonl"
    save_dataset(ds, out_file)

    loaded1 = load_dataset(out_file)
    loaded2 = load_dataset(out_file)
    assert loaded1.cases == ds.cases
    assert loaded1.dataset_hash == loaded2.dataset_hash
    assert len(loaded1.dataset_hash) == 64


def test_load_dataset_empty_and_blank_lines(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n   \n", encoding="utf-8")
    ds = load_dataset(empty_file)
    assert ds.cases == []

    one_line = tmp_path / "one.jsonl"
    one_line.write_text(
        '\n{"id":"q1","query":"Q?","query_class":"factual","evidence":[{"source":"a.md"}]}\n\n',
        encoding="utf-8",
    )
    ds2 = load_dataset(one_line)
    assert len(ds2.cases) == 1
    assert ds2.cases[0].status == "reviewed"
    assert ds2.cases[0].evidence[0].quote is None


@pytest.mark.parametrize(
    "bad_line",
    [
        "{not json",
        '{"query":"Q?","query_class":"factual","evidence":[{"source":"a.md"}]}',  # missing id
        '{"id":"q1","query":"   ","query_class":"factual","evidence":[{"source":"a.md"}]}',
        '{"id":"q1","query":"Q?","query_class":"","evidence":[{"source":"a.md"}]}',
        '{"id":"q1","query":"Q?","query_class":"factual","evidence":[]}',
        '{"id":"q1","query":"Q?","query_class":"factual","evidence":[{"quote":"x"}]}',
        '{"id":"q1","query":"Q?","query_class":"factual","evidence":[{"source":"a.md"}],"status":"bad"}',
    ],
)
def test_load_dataset_rejects_malformed_rows(tmp_path: Path, bad_line: str) -> None:
    p = tmp_path / "bad.jsonl"
    p.write_text(bad_line + "\n", encoding="utf-8")
    with pytest.raises(DatasetError):
        load_dataset(p)


def test_load_dataset_rejects_duplicate_ids(tmp_path: Path) -> None:
    p = tmp_path / "dup.jsonl"
    row = '{"id":"q1","query":"Q?","query_class":"factual","evidence":[{"source":"a.md"}]}\n'
    p.write_text(row + row, encoding="utf-8")
    with pytest.raises(DatasetError, match="duplicate"):
        load_dataset(p)


def test_load_dataset_missing_file_raises_dataset_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetError):
        load_dataset(tmp_path / "nope.jsonl")


def test_filter_dataset_draft_vs_reviewed() -> None:
    ds = EvalDataset(
        cases=[
            EvalCase(
                id="r1",
                query="Q1",
                query_class="factual",
                evidence=[Evidence("a.md")],
                status="reviewed",
            ),
            EvalCase(
                id="d1",
                query="Q2",
                query_class="factual",
                evidence=[Evidence("a.md")],
                status="draft",
            ),
        ],
        dataset_hash="abc",
    )
    reviewed_only = filter_dataset(ds, include_drafts=False)
    assert [c.id for c in reviewed_only.cases] == ["r1"]
    all_rows = filter_dataset(ds, include_drafts=True)
    assert [c.id for c in all_rows.cases] == ["r1", "d1"]


def test_normalize_for_match_handles_whitespace_and_unicode() -> None:
    assert normalize_for_match("hello\r\n  world\t!") == "hello world !"
    assert normalize_for_match("e\u0301") == normalize_for_match("\u00e9")


def test_resolve_doc_source_handles_exact_basename_and_ambiguity() -> None:
    docs = {
        "/corpus/sub1/guide.md": "hello",
        "/corpus/sub2/guide.md": "world",
        "/corpus/unique.md": "unique text",
    }
    assert resolve_doc_source("/corpus/sub1/guide.md", docs) == ("/corpus/sub1/guide.md", None)
    assert resolve_doc_source("sub1/guide.md", docs) == ("/corpus/sub1/guide.md", None)
    assert resolve_doc_source("unique.md", docs) == ("/corpus/unique.md", None)

    resolved, err = resolve_doc_source("guide.md", docs)
    assert resolved is None and err is not None and "ambiguous" in err

    resolved2, err2 = resolve_doc_source("missing.md", docs)
    assert resolved2 is None and err2 is not None and "missing" in err2


def test_validate_dataset_checks_quotes_and_doc_only_rows() -> None:
    docs = {
        "/docs/intro.md": "OpenRAG turns raw\n\ndocuments into searchable indexes.",
        "/docs/ref.md": "Default store is Qdrant.",
    }
    ds = EvalDataset(
        cases=[
            EvalCase(
                id="ok_quote",
                query="What does OpenRAG do?",
                query_class="factual",
                evidence=[Evidence(source="intro.md", quote="raw   documents into searchable")],
            ),
            EvalCase(
                id="ok_doc_only",
                query="What is default?",
                query_class="factual",
                evidence=[Evidence(source="ref.md", quote=None)],
            ),
            EvalCase(
                id="bad_quote",
                query="Stale?",
                query_class="factual",
                evidence=[Evidence(source="intro.md", quote="text that does not exist")],
            ),
            EvalCase(
                id="bad_file",
                query="Missing?",
                query_class="factual",
                evidence=[Evidence(source="ghost.md", quote="anything")],
            ),
        ],
        dataset_hash="h",
    )
    report = validate_dataset(ds, docs)
    assert not report.ok
    assert report.checked_cases == 4
    assert report.valid_cases == 2
    assert {issue.case_id for issue in report.issues} == {"bad_quote", "bad_file"}
