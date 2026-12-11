"""Download and convert public RAG benchmarks (AllenAI QASPER + BEIR SciFact) for OpenRAG.

Zero external dataset libraries required — uses only stdlib + ``httpx`` (core OpenRAG dep).

Usage:
    python benchmarks/prepare_datasets.py
    python benchmarks/prepare_datasets.py --datasets qasper scifact --qasper-papers 60
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import httpx

from open_rag.eval.dataset import compute_dataset_hash, normalize_for_match, save_dataset
from open_rag.eval.types import EvalCase, EvalDataset, Evidence

QASPER_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz"
SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"using cached download: {dest}")
        return dest
    print(f"downloading {url} -> {dest} ...")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as out:
            for chunk in resp.iter_bytes(chunk_size=1 << 16):
                out.write(chunk)
        tmp.replace(dest)
    print(f"downloaded {dest.stat().st_size / (1024 * 1024):.2f} MiB")
    return dest


def _clean_md_heading(text: str) -> str:
    return " ".join(text.replace("#", "").splitlines()).strip() or "Section"


def _render_qasper_markdown(paper: dict[str, Any]) -> str:
    parts: list[str] = []
    title = _clean_md_heading(str(paper.get("title") or "Untitled Paper"))
    parts.append(f"# {title}")
    abstract = str(paper.get("abstract") or "").strip()
    if abstract:
        parts.append("## Abstract")
        parts.append(abstract)
    for sec in paper.get("full_text") or []:
        sec_name = _clean_md_heading(str(sec.get("section_name") or ""))
        paras = [str(p).strip() for p in (sec.get("paragraphs") or []) if str(p).strip()]
        if not paras:
            continue
        parts.append(f"## {sec_name}")
        parts.extend(paras)
    return "\n\n".join(parts) + "\n"


def _classify_qasper_answer(ans: dict[str, Any], num_ev: int) -> str:
    if num_ev > 1:
        return "multi_evidence"
    if ans.get("yes_no") is not None:
        return "boolean"
    if ans.get("extractive_spans"):
        return "extractive"
    return "abstractive"


def prepare_qasper(
    out_root: Path,
    *,
    max_papers: int = 60,
    max_cases: int = 180,
    max_cases_per_paper: int = 4,
) -> tuple[int, int]:
    """Download QASPER v0.3 test split and write Markdown papers + verified golden.jsonl."""
    archive = _download(QASPER_URL, out_root / "_downloads" / "qasper-test-v0.3.tgz")
    raw_data: dict[str, Any] | None = None
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if member.name.endswith(".json") and "test" in member.name.lower():
                f = tf.extractfile(member)
                if f is not None:
                    raw_data = json.loads(f.read().decode("utf-8"))
                    break
    if raw_data is None:
        raise RuntimeError(f"could not locate QASPER test JSON inside {archive}")

    corpus_dir = out_root / "qasper" / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for old in corpus_dir.glob("*.md"):
        old.unlink()

    cases: list[EvalCase] = []
    papers_written = 0
    seen_queries: set[str] = set()

    for paper_id in sorted(raw_data.keys()):
        if papers_written >= max_papers:
            break
        paper = raw_data[paper_id]
        md_text = _render_qasper_markdown(paper)
        norm_doc = normalize_for_match(md_text)
        if len(norm_doc) < 1500:
            continue

        paper_cases: list[EvalCase] = []
        fname = f"qasper_{paper_id}.md"

        for qa in paper.get("qas") or []:
            if (
                len(paper_cases) >= max_cases_per_paper
                or len(cases) + len(paper_cases) >= max_cases
            ):
                break
            question = str(qa.get("question") or "").strip()
            if not question or question.lower() in seen_queries:
                continue

            best_ev: list[Evidence] = []
            best_class = "extractive"
            for ann in qa.get("answers") or []:
                ans = ann.get("answer") or {}
                if ans.get("unanswerable"):
                    continue
                raw_evs = ans.get("evidence") or []
                verified_quotes: list[str] = []
                for ev_text in raw_evs:
                    s = str(ev_text or "").strip()
                    if not s or s.upper().startswith("FLOAT SELECTED"):
                        continue
                    norm_q = normalize_for_match(s)
                    if len(norm_q) >= 25 and norm_q in norm_doc and s not in verified_quotes:
                        verified_quotes.append(s)
                if verified_quotes:
                    best_ev = [Evidence(source=fname, quote=q) for q in verified_quotes[:3]]
                    best_class = _classify_qasper_answer(ans, len(best_ev))
                    break

            if not best_ev:
                continue

            seen_queries.add(question.lower())
            qid = str(qa.get("question_id") or f"{paper_id}_{len(paper_cases)}")
            paper_cases.append(
                EvalCase(
                    id=f"qasper_{qid[:16]}",
                    query=question,
                    query_class=best_class,
                    evidence=best_ev,
                    status="reviewed",
                    notes=f"QASPER v0.3 paper {paper_id}",
                )
            )

        if paper_cases:
            (corpus_dir / fname).write_text(md_text, encoding="utf-8")
            papers_written += 1
            cases.extend(paper_cases)

    ds = EvalDataset(cases=cases, dataset_hash=compute_dataset_hash(cases))
    golden_path = out_root / "qasper" / "golden.jsonl"
    save_dataset(ds, golden_path)
    print(f"QASPER ready: {papers_written} papers, {len(cases)} verified cases -> {golden_path}")
    return papers_written, len(cases)


def prepare_scifact(
    out_root: Path,
    *,
    max_docs: int = 1000,
    max_cases: int = 300,
    seed: int = 42,
) -> tuple[int, int]:
    """Download BEIR SciFact ZIP and write Markdown docs + golden.jsonl."""
    archive = _download(SCIFACT_URL, out_root / "_downloads" / "scifact.zip")

    corpus: dict[str, dict[str, str]] = {}
    queries: dict[str, str] = {}
    qrels: dict[str, list[str]] = {}

    with zipfile.ZipFile(archive, "r") as zf:
        names = zf.namelist()
        corpus_name = next(n for n in names if n.endswith("corpus.jsonl"))
        queries_name = next(n for n in names if n.endswith("queries.jsonl"))
        qrels_name = next(n for n in names if n.endswith("qrels/test.tsv"))

        with zf.open(corpus_name) as f:
            for line in f:
                row = json.loads(line.decode("utf-8"))
                corpus[str(row["_id"])] = {
                    "title": str(row.get("title") or "").strip(),
                    "text": str(row.get("text") or "").strip(),
                }

        with zf.open(queries_name) as f:
            for line in f:
                row = json.loads(line.decode("utf-8"))
                queries[str(row["_id"])] = str(row.get("text") or "").strip()

        with zf.open(qrels_name) as f:
            reader = csv.DictReader(
                (line.decode("utf-8") for line in f),
                delimiter="\t",
            )
            for row in reader:
                if int(row["score"]) > 0:
                    qrels.setdefault(str(row["query-id"]), []).append(str(row["corpus-id"]))

    query_ids = sorted(qid for qid in qrels if qid in queries)[:max_cases]
    relevant_doc_ids = {doc_id for qid in query_ids for doc_id in qrels[qid] if doc_id in corpus}

    distractor_pool = sorted(doc_id for doc_id in corpus if doc_id not in relevant_doc_ids)
    rng = random.Random(seed)
    rng.shuffle(distractor_pool)
    needed_distractors = max(0, max_docs - len(relevant_doc_ids))
    selected_doc_ids = sorted(relevant_doc_ids | set(distractor_pool[:needed_distractors]))

    corpus_dir = out_root / "scifact" / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for old in corpus_dir.glob("*.md"):
        old.unlink()

    for doc_id in selected_doc_ids:
        item = corpus[doc_id]
        title = _clean_md_heading(item["title"] or f"SciFact {doc_id}")
        md = f"# {title}\n\n{item['text']}\n"
        (corpus_dir / f"scifact_{doc_id}.md").write_text(md, encoding="utf-8")

    cases: list[EvalCase] = []
    for qid in query_ids:
        rel_docs = [d for d in qrels[qid] if d in corpus]
        if not rel_docs:
            continue
        qclass = "multi_evidence" if len(rel_docs) > 1 else "single_evidence"
        cases.append(
            EvalCase(
                id=f"scifact_{qid}",
                query=queries[qid],
                query_class=qclass,
                evidence=[Evidence(source=f"scifact_{d}.md", quote=None) for d in rel_docs],
                status="reviewed",
                notes="BEIR SciFact test split",
            )
        )

    ds = EvalDataset(cases=cases, dataset_hash=compute_dataset_hash(cases))
    golden_path = out_root / "scifact" / "golden.jsonl"
    save_dataset(ds, golden_path)
    print(f"SciFact ready: {len(selected_doc_ids)} docs, {len(cases)} cases -> {golden_path}")
    return len(selected_doc_ids), len(cases)


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare public OpenRAG benchmark datasets.")
    ap.add_argument(
        "--out",
        default="benchmarks/data",
        help="output root directory (default: benchmarks/data)",
    )
    ap.add_argument(
        "--datasets",
        nargs="+",
        choices=["qasper", "scifact"],
        default=["qasper", "scifact"],
        help="which datasets to prepare",
    )
    ap.add_argument("--qasper-papers", type=int, default=60)
    ap.add_argument("--qasper-max-cases", type=int, default=180)
    ap.add_argument("--scifact-docs", type=int, default=1000)
    ap.add_argument("--scifact-max-cases", type=int, default=300)
    args = ap.parse_args()

    out_root = Path(args.out)
    if "qasper" in args.datasets:
        prepare_qasper(
            out_root,
            max_papers=args.qasper_papers,
            max_cases=args.qasper_max_cases,
        )
    if "scifact" in args.datasets:
        prepare_scifact(
            out_root,
            max_docs=args.scifact_docs,
            max_cases=args.scifact_max_cases,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
