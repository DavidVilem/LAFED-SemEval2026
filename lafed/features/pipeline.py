#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lafed.features.pipeline
=======================

Orchestrator that builds the COMPLETE feature set used by LAFED, combining
the three feature families:

  - Base features      (lafed.features.base)
  - Stylometric add-on (lafed.features.stylometric)
  - Proxy features     (lafed.features.proxy)

It joins the new features with the original columns (code, prompt, etc.)
without dropping anything: if a feature already exists in the input, the
existing one is preserved.

Typical usage
-------------
From the project root:

    python -m lafed.features.pipeline \
        --input  data/train.parquet \
        --output data/train_complete_features.parquet

If your --input is a parquet of features (without 'code'), pass the original:

    python -m lafed.features.pipeline \
        --input  data/train_features_base.parquet \
        --original_data data/train.parquet \
        --output data/train_complete_features.parquet

Notes
-----
- Aligns by ID if present in both DataFrames; otherwise aligns by row order
  (requires equal number of rows).
- Importable: the helper functions can be reused from other Python code.
"""

import argparse
import sys
from pathlib import Path
import pandas as pd

# Direct package imports (replaces the old "load_local_module" trick).
# This works because the three modules live in the same package.
from . import base as feat_base
from . import stylometric as feat_stylometric
from . import proxy as feat_proxy


def align_features_with_original(
    df_features: pd.DataFrame,
    df_original: pd.DataFrame,
) -> pd.DataFrame:
    """Return a DataFrame containing all columns from df_features plus any
    columns from df_original that are missing in df_features.

    Alignment strategy:
      1. If df_features already contains 'code', do nothing.
      2. Else if both DataFrames share an 'ID' column, merge on ID.
      3. Else require equal length and align by row order.
    """
    # Already has source code -> assume it brings the originals
    if "code" in df_features.columns:
        return df_features

    if "ID" in df_features.columns and "ID" in df_original.columns:
        df_o = df_original.set_index("ID", drop=False)
        df_f = df_features.set_index("ID", drop=False)
        missing = [c for c in df_o.columns if c not in df_f.columns]
        merged = df_f.join(df_o[missing], how="left").reset_index(drop=True)
        return merged

    if len(df_features) != len(df_original):
        raise ValueError(
            f"Cannot align: features has {len(df_features)} rows and original "
            f"has {len(df_original)}. Provide a shared ID or ensure equal length."
        )

    merged = df_features.copy()
    for c in df_original.columns:
        if c not in merged.columns:
            merged[c] = df_original[c].values
    return merged


def compute_all_features(
    df_with_code: pd.DataFrame,
    max_rows: int | None = None,
    progress_every: int = 10_000,
) -> pd.DataFrame:
    """Compute base + stylometric + proxy features for every row using `code`."""
    if "code" not in df_with_code.columns:
        raise ValueError("Need a 'code' column in the DataFrame to extract features.")

    n = len(df_with_code) if max_rows is None else min(len(df_with_code), max_rows)
    codes = df_with_code["code"].fillna("").astype(str).values
    has_lang = "language" in df_with_code.columns
    langs = df_with_code["language"].astype(str).values if has_lang else None

    extract_base = feat_base.extract_features
    extract_stylo = feat_stylometric.extract_v7_features
    extract_proxy = feat_proxy.extract_v8_features

    rows = []
    for i in range(n):
        if progress_every and (i + 1) % progress_every == 0:
            print(f"  ... {i + 1}/{n}")

        code = codes[i]
        lang = (langs[i] if has_lang else None)
        feats = extract_base(code, lang)
        feats.update(extract_stylo(code))
        feats.update(extract_proxy(code))
        rows.append(feats)

    feat_df = pd.DataFrame(rows)

    if n != len(df_with_code):
        df_with_code = df_with_code.iloc[:n].reset_index(drop=True)
        feat_df = feat_df.reset_index(drop=True)

    return feat_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build COMPLETE LAFED feature parquet (base + stylometric + proxy)."
    )
    parser.add_argument("--input", required=True,
                        help="Input parquet (raw data with 'code', or partial features).")
    parser.add_argument("--output", required=True,
                        help="Output parquet path.")
    parser.add_argument("--original_data", default=None,
                        help="Original parquet (only required if --input lacks 'code').")
    parser.add_argument("--max_rows", type=int, default=None,
                        help="(Debug) Process only the first N rows.")
    parser.add_argument("--progress_every", type=int, default=10_000,
                        help="Progress print frequency (rows).")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)

    if not in_path.exists():
        print(f"ERROR: Input does not exist: {in_path}", file=sys.stderr)
        sys.exit(2)

    print("=" * 72)
    print("LAFED - BUILD COMPLETE FEATURES (base + stylometric + proxy)")
    print("=" * 72)

    print(f"\nLoading input: {in_path}")
    df_in = pd.read_parquet(in_path)
    print(f"   Shape: {df_in.shape}")
    print(f"   Has 'code' column? {'code' in df_in.columns}")

    if "code" not in df_in.columns:
        if not args.original_data:
            print("\nERROR: input lacks 'code'. Provide --original_data.", file=sys.stderr)
            sys.exit(2)
        orig_path = Path(args.original_data)
        if not orig_path.exists():
            print(f"ERROR: --original_data does not exist: {orig_path}", file=sys.stderr)
            sys.exit(2)
        print(f"\nLoading original_data: {orig_path}")
        df_orig = pd.read_parquet(orig_path)
        print(f"   Shape: {df_orig.shape}")
        print("\nAligning features with original columns...")
        df_work = align_features_with_original(df_in, df_orig)
        print(f"   After align: {df_work.shape}")
    else:
        df_work = df_in

    print("\nComputing base + stylometric + proxy features...")
    feat_df = compute_all_features(
        df_work,
        max_rows=args.max_rows,
        progress_every=args.progress_every,
    )
    print(f"   Features computed: {feat_df.shape[1]} columns")

    overlap = [c for c in feat_df.columns if c in df_work.columns]
    if overlap:
        print(f"\nINFO: {len(overlap)} columns already exist in input; keeping the existing ones.")
        feat_df = feat_df.drop(columns=overlap)

    df_out = pd.concat([df_work.reset_index(drop=True),
                        feat_df.reset_index(drop=True)], axis=1)
    print(f"\nOutput shape: {df_out.shape}")

    print(f"\nSaving: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(out_path, index=False)

    print("\nDone.")
    print(f"   Saved: {out_path}")
    print(f"   Total columns: {df_out.shape[1]}")
    if args.max_rows:
        print(f"   (debug --max_rows applied: {args.max_rows})")


if __name__ == "__main__":
    main()
