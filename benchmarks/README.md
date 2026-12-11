# OpenRAG Reproducible Benchmarks

This directory provides 100% reproducible, public-dataset benchmarks for OpenRAG's **retrieval & chunking evaluation** and **incremental indexing engine**. Raw downloaded corpora are written to `benchmarks/data/` (gitignored) so the repository stays lean while anyone can reproduce every number in `README.md`.

## Datasets & Licenses

| Benchmark | Source Dataset | License | Scale Used | What It Measures |
|---|---|---|---|---|
| **Standard IR Retrieval** | [BEIR SciFact](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) (test split) | Public research corpus (AllenAI / SciFact) | **1,000 docs** · **300 human-annotated queries** (~1,087–1,195 chunks) | Ranking quality (`Hit@1`, `Hit@1024`, `MRR`, `nDCG`) and statistical significance across models & chunkers |
| **Long-Doc Chunking Stress Test** | [AllenAI QASPER v0.3](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz) (test split) | **CC-BY-4.0** | **60 full NLP papers** · **177 verbatim-verified questions** (~1,059–1,831 chunks) | Chunk-size vs. `evidence_split_rate` trade-offs, token IoU, and global cross-paper retrieval over long multi-section documents |
| **Incremental Indexing** | BEIR SciFact 1,000-doc Markdown corpus | Same as above | **1,000 docs** (1,195 chunks) | Cold ingest vs. 0-embed no-op re-run vs. 1% edited + 5% renamed + 1% deleted embed savings + janitor `clean()` |

## Reproduce in 3 Commands

```bash
# 1. Download and convert both public datasets into benchmarks/data/
python benchmarks/prepare_datasets.py --datasets qasper scifact

# 2. Validate 100% of golden dataset evidence references
openrag eval validate --dataset benchmarks/data/scifact/golden.jsonl --path benchmarks/data/scifact/corpus
openrag eval validate --dataset benchmarks/data/qasper/golden.jsonl  --path benchmarks/data/qasper/corpus

# 3. Run retrieval sweeps & incremental indexing benchmark
export OPENAI_API_KEY="sk-..."
openrag eval run --eval-config benchmarks/scifact_eval.yaml \
  --out benchmarks/results/scifact_report.json \
  --markdown benchmarks/results/scifact_report.md

openrag eval run --eval-config benchmarks/qasper_eval.yaml \
  --out benchmarks/results/qasper_report.json \
  --markdown benchmarks/results/qasper_report.md

python benchmarks/run_incremental_bench.py --out benchmarks/results/incremental_report.json
```

Compare any two setups with paired bootstrap significance testing:

```bash
openrag eval compare benchmarks/results/scifact_report.json benchmarks/results/scifact_report.json \
  --setup-a "recursive@512/64 | openai:text-embedding-3-small" \
  --setup-b "recursive@512/64 | openai:text-embedding-3-large"
```

## Saved Results

- [BEIR SciFact Markdown Report](results/scifact_report.md) ([JSON](results/scifact_report.json))
- [AllenAI QASPER Markdown Report](results/qasper_report.md) ([JSON](results/qasper_report.json))
- [1,000-Doc Incremental Indexing Report](results/incremental_report.json)
