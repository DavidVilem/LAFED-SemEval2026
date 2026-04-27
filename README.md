# LAFED — Language-Agnostic Feature Engineering Detector

Cross-lingual detection of AI-generated source code.
**SemEval-2026 Task 13 — Subtask A — 5th place** (macro-F1 = 0.75209 on the official hidden test).

> Paper: *LAFED at SemEval-2026 Task 13: Language-Agnostic Feature Engineering for Cross-Lingual AI-Generated Code Detection.*
> See [`docs/LAFED_paper.pdf`](docs/LAFED_paper.pdf).

---

## Overview

LAFED detects AI-generated code across multiple programming languages **without using any language model or transformer**. It is trained on `{Python, Java, C++}` and evaluated on a multilingual test set that includes the unseen languages `{C, C#, Go, JavaScript, PHP}`.

The pipeline:

1. **Feature extraction** — 286 candidate language-agnostic features grouped in three families: structural/skeletal, character-level/whitespace stylometry, and micro-style.
2. **Feature engineering** — pairwise interactions, global z-normalization, and *leakage-aware* selection that explicitly penalizes language predictivity.
3. **Joint optimization** — Optuna (TPE) jointly tunes 9 XGBoost hyperparameters and 2 selection thresholds (700 trials).
4. **Training** — 5-fold stratified CV ensemble + LOLO (Leave-One-Language-Out) per-language models.
5. **Post-processing** (evaluated, not used) — isotonic calibration, label-shift correction.

| Metric                              | Value    |
| ----------------------------------- | -------- |
| Macro-F1 (organizer test, 1 K)      | 0.7570   |
| Macro-F1 (official hidden test)     | 0.75209  |
| Macro-F1 (OOF, in-distribution)     | 0.9740   |
| OOF–test gap                        | 0.2170   |
| Selected features                   | 214      |

Best per-language F1 on the 1 K test split: C# 0.7753 · JavaScript 0.7683 · Python 0.8004 · Java 0.7161 · C++ 0.7208 · C 0.6912 · Go 0.6400 · PHP 0.5238.

---

## Repository layout

```
LAFED/
├── lafed/                        # Importable Python package
│   ├── features/
│   │   ├── base.py               # Base features  (~169) - whitespace, structure, vocab
│   │   ├── stylometric.py        # Stylometric add-on - entropy, micro-patterns
│   │   ├── proxy.py              # Perplexity/burstiness proxies
│   │   └── pipeline.py           # Combines the three families
│   ├── models/
│   │   └── train.py              # XGBoost + Optuna + 5-fold CV + LOLO
│   └── utils/
├── scripts/                      # CLI entry points
│   ├── extract_features.py
│   └── train_model.py
├── configs/
│   └── default.yaml              # Default hyperparameters / paths
├── data/                         # Place your parquet files here (gitignored)
├── docs/
│   ├── architecture.png          # System diagram (Figure 1 of the paper)
│   └── LAFED_paper.pdf           # Camera-ready paper
├── results/
│   └── training_log.txt          # Full log of the winning Optuna run (Trial 243)
├── tests/
├── requirements.txt
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Installation

Tested on Python 3.10+, Windows / Linux. CUDA optional (XGBoost can use GPU).

```bash
git clone https://github.com/DavidVilem/LAFED-SemEval2026.git
cd LAFED-SemEval2026
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                   # editable install of the lafed package
```

---

## Data

The dataset is provided by the SemEval-2026 Task 13 organizers; we do not redistribute it. Place the parquet files in `data/`:

```
data/
├── train.parquet          # 500,000 samples in {Python, Java, C++}
└── test.parquet           # 1,000 samples in 8 languages (5 unseen)
```

See [`data/README.md`](data/README.md) for column expectations.

---

## Usage

### 1) Extract features

```bash
python -m lafed.features.pipeline \
    --input  data/train.parquet \
    --output data/train_complete_features.parquet

python -m lafed.features.pipeline \
    --input  data/test.parquet \
    --output data/test_complete_features.parquet
```

This produces parquets with the original columns plus all base + stylometric + proxy features.

### 2) Train the model

```bash
python -m lafed.models.train \
    --train_features data/train_complete_features.parquet \
    --test_features  data/test_complete_features.parquet \
    --output_dir     results/model_lafed \
    --n_trials       700 \
    --f1_target      0.85 \
    --use_gpu        1
```

The training script performs the full pipeline: feature interactions, leakage-aware selection, Optuna optimization, 5-fold CV ensemble, single-model baseline, calibration, label-shift, percentile thresholds, and LOLO models. Artifacts (best model, selected features, per-language analysis) are saved to `--output_dir`.

### 3) Reproduce the winning run

The Optuna log of the official submission (Trial 243) is in [`results/training_log.txt`](results/training_log.txt). The best hyperparameters are saved together with the model in `results/model_lafed/`.

---

## Method (one-paragraph summary)

We hypothesize that cross-language generalization is driven primarily by *language-invariant* signals. We therefore design 286 features spanning (i) **skeletal structure** (indentation, control-flow density, McCabe/Halstead approximations), (ii) **character/whitespace stylometry** (informative n-grams, space-run statistics, indentation-multiples proxy, character entropy), and (iii) **micro-style patterns** (operator spacing, blank-line patterns, indentation consistency). We add a small set of pairwise interactions, apply global z-normalization, and select features with a leakage-aware criterion that filters out language-predictive ones. XGBoost is trained on the resulting 214 features, with hyperparameters and the two selection thresholds jointly optimized by Optuna for 700 trials. The most important signals are whitespace cues — `tab_space_mix_ratio` and its interactions account for over 30% of the gain.

---

## Reproducibility

- Random seed: **42**
- Cross-validation: 5-fold stratified
- Optuna sampler: TPE, 700 trials
- Hyperparameters and seeds are saved with each model
- LOLO models use `language` as the held-out group

---

## Citation

If you use this code or build on the system, please cite:

```bibtex
@inproceedings{villate2026lafed,
  title     = {{LAFED} at {SemEval-2026} Task 13: Language-Agnostic Feature
               Engineering for Cross-Lingual {AI}-Generated Code Detection},
  author    = {Villate, Juan David},
  booktitle = {Proceedings of the 20th International Workshop on Semantic
               Evaluation (SemEval-2026)},
  year      = {2026}
}
```

---

## License

Released under the MIT License — see [`LICENSE`](LICENSE).

---

## Contact

Juan David Villate — `jdvillate@hotmail.com` — [github.com/DavidVilem](https://github.com/DavidVilem)
