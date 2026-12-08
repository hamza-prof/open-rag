"""Golden dataset loader, serializer, filter, and quote/file validator (Phase 2A)."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from open_rag.eval.types import CaseStatus, EvalCase, EvalDataset, Evidence

__all__ = [
    "DatasetError",
    "DatasetValidationError",
    "ValidationIssue",
    "ValidationReport",
    "compute_dataset_hash",
    "filter_dataset",
    "load_dataset",
    "normalize_for_match",
    "resolve_doc_source",
    "save_dataset",
    "validate_dataset",
]


class DatasetError(Exception):
    """Raised when a golden JSONL file is missing, unreadable, or malformed."""


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """One broken or stale evidence reference in a golden dataset."""

    case_id: str
    source: str
    quote: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Summary of validating a dataset against parsed source documents."""

    checked_cases: int
    valid_cases: int
    issues: list[ValidationIssue]

    @property
    def ok(self) -> bool:
        return not self.issues


class DatasetValidationError(Exception):
    """Raised in fail-fast mode when dataset validation finds broken files or quotes."""

    def __init__(self, report: ValidationReport) -> None:
        self.report = report
        lines = [
            f"dataset validation failed ({len(report.issues)} issue(s) across "
            f"{report.checked_cases} case(s)):"
        ]
        for iss in report.issues[:20]:
            lines.append(f"  - [{iss.case_id}] {iss.source}: {iss.reason}")
        if len(report.issues) > 20:
            lines.append(f"  ... and {len(report.issues) - 20} more")
        super().__init__("\n".join(lines))


def normalize_for_match(text: str) -> str:
    """Normalize Unicode (NFC) and collapse runs of whitespace to single spaces."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def compute_dataset_hash(cases: list[EvalCase]) -> str:
    """Compute a deterministic SHA-256 hash over canonical case representations."""
    payload = json.dumps(
        [asdict(c) for c in cases],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _parse_evidence(raw: Any, line_no: int) -> Evidence:  # noqa: ANN401
    if not isinstance(raw, dict):
        raise DatasetError(f"line {line_no}: evidence item must be a JSON object")
    src = raw.get("source")
    if not isinstance(src, str) or not src.strip():
        raise DatasetError(f"line {line_no}: evidence item missing non-empty 'source'")
    quote = raw.get("quote")
    if quote is not None and not isinstance(quote, str):
        raise DatasetError(f"line {line_no}: evidence 'quote' must be a string or null")
    return Evidence(source=src.strip(), quote=quote)


def _parse_case(raw: Any, line_no: int) -> EvalCase:  # noqa: ANN401
    if not isinstance(raw, dict):
        raise DatasetError(f"line {line_no}: row must be a JSON object")
    cid = raw.get("id")
    if not isinstance(cid, str) or not cid.strip():
        raise DatasetError(f"line {line_no}: missing non-empty 'id'")
    query = raw.get("query")
    if not isinstance(query, str) or not query.strip():
        raise DatasetError(f"line {line_no}: missing non-empty 'query'")
    qclass = raw.get("query_class")
    if not isinstance(qclass, str) or not qclass.strip():
        raise DatasetError(f"line {line_no}: missing non-empty 'query_class'")
    raw_ev = raw.get("evidence")
    if not isinstance(raw_ev, list) or not raw_ev:
        raise DatasetError(f"line {line_no}: 'evidence' must be a non-empty list")
    evidence = [_parse_evidence(item, line_no) for item in raw_ev]

    raw_status = raw.get("status", "reviewed")
    if raw_status not in ("draft", "reviewed"):
        raise DatasetError(
            f"line {line_no}: invalid status {raw_status!r} (expected draft|reviewed)"
        )
    status: CaseStatus = raw_status

    notes = raw.get("notes")
    if notes is not None and not isinstance(notes, str):
        raise DatasetError(f"line {line_no}: 'notes' must be a string or null")

    return EvalCase(
        id=cid.strip(),
        query=query.strip(),
        query_class=qclass.strip(),
        evidence=evidence,
        status=status,
        notes=notes,
    )


def load_dataset(path: Path | str) -> EvalDataset:
    """Load and validate JSONL schema for an evaluation dataset."""
    p = Path(path)
    if not p.is_file():
        raise DatasetError(f"dataset file not found: {p}")
    try:
        raw_text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"could not read dataset {p}: {exc}") from exc

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"line {line_no}: invalid JSON ({exc.msg})") from exc
        case = _parse_case(obj, line_no)
        if case.id in seen_ids:
            raise DatasetError(f"line {line_no}: duplicate case id {case.id!r}")
        seen_ids.add(case.id)
        cases.append(case)
    return EvalDataset(cases=cases, dataset_hash=compute_dataset_hash(cases))


def save_dataset(dataset: EvalDataset, path: Path | str) -> None:
    """Write ``dataset.cases`` as UTF-8 JSONL (one JSON object per line)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(asdict(case), ensure_ascii=False, separators=(",", ":"))
        for case in dataset.cases
    ]
    content = "\n".join(lines) + ("\n" if lines else "")
    p.write_text(content, encoding="utf-8")


def filter_dataset(dataset: EvalDataset, *, include_drafts: bool = False) -> EvalDataset:
    """Return a dataset filtered by review status (excludes ``draft`` unless requested)."""
    if include_drafts:
        cases = list(dataset.cases)
    else:
        cases = [c for c in dataset.cases if c.status == "reviewed"]
    return EvalDataset(
        cases=cases,
        dataset_hash=compute_dataset_hash(cases),
        version=dataset.version,
    )


def _posix(path: str) -> str:
    return path.replace("\\", "/")


def resolve_doc_source(
    evidence_source: str, doc_keys: dict[str, str] | set[str] | list[str]
) -> tuple[str | None, str | None]:
    """Resolve an evidence ``source`` (full path, relative suffix, or basename) against corpus keys.

    Returns ``(resolved_key, error_reason)``.
    """
    keys = list(doc_keys.keys()) if isinstance(doc_keys, dict) else list(doc_keys)
    if evidence_source in keys:
        return evidence_source, None

    norm_target = _posix(evidence_source).lstrip("./")
    norm_keys = {k: _posix(k) for k in keys}

    # Exact normalized or path-boundary suffix match (e.g. "sub1/guide.md")
    suffix_matches = [
        k for k, nk in norm_keys.items() if nk == norm_target or nk.endswith("/" + norm_target)
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0], None
    if len(suffix_matches) > 1:
        return None, f"ambiguous source {evidence_source!r}: matches {sorted(suffix_matches)}"

    # Basename match
    target_name = Path(norm_target).name
    base_matches = [k for k, nk in norm_keys.items() if Path(nk).name == target_name]
    if len(base_matches) == 1:
        return base_matches[0], None
    if len(base_matches) > 1:
        return None, f"ambiguous source {evidence_source!r}: matches {sorted(base_matches)}"

    return None, f"missing source {evidence_source!r}"


def validate_dataset(dataset: EvalDataset, doc_texts: dict[str, str]) -> ValidationReport:
    """Validate that every evidence source exists and every non-null quote appears in its doc."""
    norm_docs = {k: normalize_for_match(v) for k, v in doc_texts.items()}
    issues: list[ValidationIssue] = []
    bad_cases: set[str] = set()

    for case in dataset.cases:
        for ev in case.evidence:
            resolved, err = resolve_doc_source(ev.source, doc_texts)
            if resolved is None:
                issues.append(
                    ValidationIssue(
                        case_id=case.id,
                        source=ev.source,
                        quote=ev.quote,
                        reason=err or "missing source",
                    )
                )
                bad_cases.add(case.id)
                continue
            if ev.quote is not None:
                norm_quote = normalize_for_match(ev.quote)
                if not norm_quote:
                    issues.append(
                        ValidationIssue(
                            case_id=case.id,
                            source=ev.source,
                            quote=ev.quote,
                            reason="empty quote",
                        )
                    )
                    bad_cases.add(case.id)
                elif norm_quote not in norm_docs[resolved]:
                    issues.append(
                        ValidationIssue(
                            case_id=case.id,
                            source=ev.source,
                            quote=ev.quote,
                            reason="quote not found in document",
                        )
                    )
                    bad_cases.add(case.id)

    valid_cases = len(dataset.cases) - len(bad_cases)
    return ValidationReport(
        checked_cases=len(dataset.cases),
        valid_cases=valid_cases,
        issues=issues,
    )
