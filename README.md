# Deconstructing PT-OIE-EXTRACTOR

Code, data, and outputs for the article *Deconstructing UD+Attention for Open
Information Extraction on Brazilian Portuguese* (Oliveira, Claro, and Araújo;
under review).

PT-OIE-EXTRACTOR is a training-free Open Information Extraction system for
Brazilian Portuguese. It generates candidate triples from Universal Dependencies
patterns, reranks competing candidates with preselected BERTimbau attention heads,
and can apply a rule-based validation layer. The article takes the system apart on
the BIA corpus. Every number it reports comes from a script in `scripts/` and an
output in `outputs/`; [REPRODUCE.md](REPRODUCE.md) maps each table, figure, and
number to its command and file.

## Repository structure

```text
├── src/
│   ├── extractor.py          # the extractor: UD patterns, attention stage, validation layer
│   ├── run_experiment.py     # one configuration
│   ├── run_all_ablations.py  # the 26 ablation labels
│   └── benchmark/            # corpus loading, matching protocols, bootstrap
├── scripts/                  # every analysis behind the article (see REPRODUCE.md)
├── configs/                  # benchmark and system configurations
├── data/                     # BIA and UD Bosque (see data/README.md)
├── figures/                  # Figure 2
├── outputs/                  # predictions, metrics, and intervals used in the article
└── tests/
```

Docstrings and comments in the code are in Portuguese; documentation is in
English.

## Quick start

Python 3.12 on Linux. A CUDA GPU speeds up attention but is not required.

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # with conda: export PYTHONNOUSERSITE=1
pip install -r requirements.txt
python -c "import stanza; stanza.download('pt')"
python -m pytest -q
```

Run the best configuration on BIA:

```bash
python -m src.run_experiment \
  --gold data/bia_gold_sentences.jsonl --bosque data/pt_bosque-ud-train.conllu \
  --output-dir runs/rq3_attn_on_thr0 --dataset-name bia \
  --heads-mode rank --top-k-heads 10 --attn-threshold 0.0 --theory-mode off
```

The first attention-enabled run downloads `neuralmind/bert-base-portuguese-cased`
from Hugging Face. `--attn-threshold` is accepted but not applied on the active
extraction path (Section 5.1 of the article).

## Ablation labels

`python -m src.run_all_ablations --list` lists the 26 labels (`rq1_baseline_ud_puro`
… `rq8_best_config_no_E4`). They contain 25 distinct configurations and produce
ten distinct outputs. The labels are shared with the article. `run_all_ablations`
reuses cached metrics in its output directory; use `--force` after any change to
code, model, corpus, parser, or configuration.

## Matching protocols

`strict`, `tolerant`, `carb_style`, and `bia_legacy` are implemented in
`src/benchmark/evaluation.py` and described in Section 3.3 of the article.
`carb_style` is an internal protocol inspired by CaRB, not the CaRB scorer.
`bia_legacy` is the project's legacy matcher, used for the ablation.

## Licenses

- Code: MIT ([LICENSE](LICENSE)).
- Data: BIA is distributed under CC BY-SA 4.0 as a derivative of SQuAD 2.0; UD
  Bosque keeps its CC BY-SA 4.0 license (see [data/README.md](data/README.md)).

## Citation

Please cite the article (the reference will be updated on publication) and the
Zenodo archive of this repository given in its Data availability statement.
