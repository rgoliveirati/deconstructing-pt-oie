# Reproducing the article

Oliveira, Claro, and Araújo, *Deconstructing UD+Attention for Open Information
Extraction on Brazilian Portuguese*. Each table, figure, and number of the article
is listed below with the script that produces it and the output file that holds
it. All outputs are committed, so every number can be checked without running
anything.

Two levels of reproduction:

- **Re-scoring** (section A) recomputes scores, intervals, and tables from the
  saved predictions. CPU only, minutes.
- **Re-extraction** (section B) regenerates the predictions and the analyses that
  run the extractor. CPU or GPU.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import stanza; stanza.download('pt')"
python -m pytest -q
```

A `venv` ignores packages in `~/.local`. With a conda environment, run
`export PYTHONNOUSERSITE=1` before installing and running, or user-level packages
(for example another PyTorch build) are imported instead of the pinned ones.

The released environment pins Python 3.12, PyTorch 2.5.1 (CUDA 12.4),
Transformers 4.48.2, and Stanza 1.10.1; a clean installation reproduces the
output of all 26 ablation labels triple for triple
(`outputs/benchmark/manifest.json` records the environment of the benchmark run).

Bootstrap intervals are sentence-level, 10,000 replicates, seed 42, with the same
resampled sentences for every configuration, so differences are paired. The
extractor seed is 13.

## Map of the article

| Article | Command | Output |
|---|---|---|
| Table 1. UD patterns | `python scripts/pattern_shares.py` | `outputs/benchmark/metrics/pattern_shares.json` |
| Table 2. Rule positions and status | `python scripts/audit_rule_subsumption.py` (B) | `outputs/rule_audit/subsumption.json` (`static_verdict`) |
| Table 3. Ablation and bootstrap intervals | `python scripts/ablation_cis.py` | `outputs/ablation_cis.json` |
| Table 3. Control row | `python scripts/attention_controls.py` (B) | `outputs/attention_controls/attention_controls.json` |
| Table 4. Four matching protocols | `python scripts/evaluate_benchmark.py` | `outputs/benchmark/metrics/metrics_by_system_protocol.csv`, system `pt_oie` |
| Table 5. Checks that fire on the best configuration | `python scripts/validation_bia_counts.py` (B) | `outputs/rule_audit/bia_reference_violations.json` |
| Figure 2. Open head search | `python scripts/head_search.py` (B), then `python scripts/plot_head_search.py` | `outputs/head_search/head_gains_open_search.json`, `figures/head_search.pdf` |

| Section | Number | Source |
|---|---|---|
| 3.2 | 262 sentences, 427 triples | `outputs/benchmark/corpus_validation.json` (`python scripts/validate_corpus.py`) |
| 3.2 | mean 1.63, median 1, maximum 9 triples per sentence | `gold_per_sentence_*` in `outputs/benchmark/metrics/bia_reference_redundancy.json` (`python scripts/bia_reference_redundancy.py`) |
| 3.2, 5.4 | 37.8% of sentences with two variants of one proposition | `outputs/benchmark/metrics/bia_reference_redundancy.json` (`python scripts/bia_reference_redundancy.py`) |
| 3.3, Table 4 | 18 exact duplicates removed | `n_dedup_removed` in `outputs/benchmark/metrics/metrics_by_system_protocol.csv` |
| 5.1 | 293 groups, 60 competing, all tied; controls identical in 262 sentences | `outputs/attention_controls/attention_controls.json` |
| 5.1 | 67 of 605 baseline triples removed by the attention stage | `n_triples` of `rq1_baseline_ud_puro` and `rq3_attn_on_thr0` in `outputs/ablation_cis.json` |
| 5.1 | output identical for τ ∈ {0.00, …, 0.30}; 293 and 333 of 334 scores below τ = 0.15 and 0.30 | `outputs/benchmark/metrics/attention_threshold_sweep.json` (`python scripts/attention_threshold_sweep.py`, B); field `confidence` in `outputs/benchmark/normalized/pt_oie.jsonl` |
| 5.1 | 334 of 538 triples with an attention score; the other 204 by pattern | fields `confidence` and `metadata.pattern_ud` in `outputs/benchmark/normalized/pt_oie.jsonl` |
| 5.2 | filter mode removes 46 of 605 baseline triples, 19 correct | `n_triples` and `tp` of `rq1_baseline_ud_puro` and `rq4_theory_all_on` in `outputs/ablation_cis.json` |
| 5.3 | best subject head L6H11; 4 and 3 of the ten best heads inside the windows | `outputs/head_search/head_gains_open_search.json` |
| 5.4 | `cop`: 78 triples, 4 tolerant matches | `outputs/benchmark/metrics/metrics_by_pattern.csv` |

## A. Re-scoring from saved predictions

```bash
python scripts/ablation_cis.py                 # Table 3
python scripts/evaluate_benchmark.py           # Table 4, per-pattern metrics, bootstrap
python scripts/pattern_shares.py               # Table 1
python scripts/bia_reference_redundancy.py     # reference redundancy
python scripts/validate_corpus.py              # corpus statistics
python scripts/plot_head_search.py             # Figure 2
```

## B. Re-extraction

These commands regenerate predictions; compare the new files with the committed
ones.

```bash
# Ablation: 26 labels; outputs/ablation keeps sentence and triples per label
python -m src.run_all_ablations --output-dir runs/ablation --force
python scripts/ablation_cis.py --ablation-dir runs/ablation --output runs/ablation_cis.json

# Best configuration and UD baseline on BIA (writes outputs/benchmark/normalized/)
python -m scripts.run_benchmark --config configs/benchmark.yaml --systems pt_oie ud_baseline
python -m scripts.evaluate_benchmark

# Analyses that run the extractor
python scripts/attention_controls.py
python scripts/attention_threshold_sweep.py
python scripts/audit_rule_subsumption.py
python scripts/validation_bia_counts.py
python scripts/head_search.py
```
