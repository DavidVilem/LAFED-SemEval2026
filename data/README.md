# `data/` — input parquet files

The dataset for SemEval-2026 Task 13 is provided by the task organizers and is **not redistributed** in this repository. Place your parquet files here:

```
data/
├── train.parquet                   # 500,000 samples in {Python, Java, C++}
├── test.parquet                    # 1,000 samples in 8 languages (5 unseen)
└── (optional) validation.parquet
```

## Expected columns

| Column     | Type   | Required | Notes                                          |
| ---------- | ------ | -------- | ---------------------------------------------- |
| `code`     | string | yes      | Source code snippet                            |
| `language` | string | yes      | Programming language (e.g. "Python")           |
| `label`    | int    | for train| 1 = AI-generated, 0 = human                    |
| `ID`       | any    | optional | Stable id used to merge feature parquets       |
| `prompt`   | string | optional | Original prompt, if available                  |
| `domain`   | string | optional | algorithmic / research / production / etc.    |

The feature extraction pipeline only **needs** `code` (and optionally `language`); other columns are passed through unchanged.

## After extraction

Running `python -m lafed.features.pipeline` produces complete-feature parquets that you should place alongside the originals:

```
data/
├── train.parquet
├── test.parquet
├── train_complete_features.parquet     # generated
└── test_complete_features.parquet      # generated
```

The contents of this folder are gitignored except for this README.
