#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_features_v7_addon.py - Features adicionales para V17

NUEVAS FEATURES LANGUAGE-AGNOSTIC:
==================================

1. CHARACTER-LEVEL ENTROPY
   - Entropy de caracteres individuales
   - Entropy de bigramas de caracteres
   - Distribución de tipos de caracteres

2. COGNITIVE COMPLEXITY PROXIES
   - Complejidad visual del código
   - Densidad de información
   - Patrones de lectura humana

3. MICRO-TEMPORAL PATTERNS
   - Variabilidad en longitud de statements
   - Patrones de "respiración" del código
   - Ritmo de cambios estructurales

4. COMPRESSION-BASED FEATURES
   - Ratio de compresión por bloques
   - Redundancia local vs global
   - Predictibilidad del código

5. WHITESPACE FORENSICS (EXPANDIDO)
   - Patrones de indentación por bloque
   - Consistency score expandido
   - Anomalías de whitespace

Este archivo se ejecuta DESPUÉS de build_features_v6.py y agrega
columnas al parquet existente.

Uso:
python build_features_v7_addon.py \
  --input train_features_v6.parquet \
  --original_data train.parquet \
  --output train_features_v7.parquet
"""

import re
import math
import zlib
import argparse
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# ============================================================================
# CHARACTER-LEVEL ENTROPY FEATURES
# ============================================================================
def entropy(vals: List) -> float:
    """Calculate Shannon entropy."""
    if not vals:
        return 0.0
    cnt = Counter(vals)
    n = len(vals)
    probs = [v / n for v in cnt.values()]
    return float(-sum(p * math.log2(p) if p > 0 else 0 for p in probs))


def extract_char_entropy_features(code: str) -> Dict[str, float]:
    """
    Character-level entropy features.
    AI code tends to have more uniform character distributions.
    """
    features = {}
    
    if not code or len(code) < 10:
        return {
            "v7_char_entropy": 0.0,
            "v7_char_bigram_entropy": 0.0,
            "v7_alpha_ratio": 0.0,
            "v7_digit_ratio": 0.0,
            "v7_punct_ratio": 0.0,
            "v7_upper_lower_ratio": 0.0,
            "v7_char_diversity": 0.0,
        }
    
    # Character entropy
    features["v7_char_entropy"] = entropy(list(code))
    
    # Character bigram entropy
    if len(code) >= 2:
        bigrams = [code[i:i+2] for i in range(len(code)-1)]
        features["v7_char_bigram_entropy"] = entropy(bigrams)
    else:
        features["v7_char_bigram_entropy"] = 0.0
    
    # Character type ratios
    n_chars = len(code)
    n_alpha = sum(1 for c in code if c.isalpha())
    n_digit = sum(1 for c in code if c.isdigit())
    n_punct = sum(1 for c in code if c in '.,;:!?()[]{}+-*/<>=&|^~@#$%')
    n_upper = sum(1 for c in code if c.isupper())
    n_lower = sum(1 for c in code if c.islower())
    
    features["v7_alpha_ratio"] = n_alpha / n_chars
    features["v7_digit_ratio"] = n_digit / n_chars
    features["v7_punct_ratio"] = n_punct / n_chars
    features["v7_upper_lower_ratio"] = n_upper / max(n_lower, 1)
    
    # Character diversity (unique chars / total)
    features["v7_char_diversity"] = len(set(code)) / n_chars
    
    return features


# ============================================================================
# COGNITIVE COMPLEXITY PROXIES
# ============================================================================
def extract_cognitive_features(code: str, lines: List[str]) -> Dict[str, float]:
    """
    Cognitive complexity proxies.
    Measures how "hard" code is to read for humans.
    """
    features = {}
    
    non_empty = [l for l in lines if l.strip()]
    if not non_empty:
        return {
            "v7_visual_complexity": 0.0,
            "v7_info_density": 0.0,
            "v7_line_variety": 0.0,
            "v7_nesting_variance": 0.0,
            "v7_cognitive_load": 0.0,
        }
    
    # Visual complexity: measure of visual "noise"
    # Count characters that increase visual complexity
    visual_complex_chars = sum(1 for c in code if c in '{}[]()<>|&^~')
    features["v7_visual_complexity"] = visual_complex_chars / max(len(code), 1)
    
    # Information density: non-whitespace chars per line
    non_ws = sum(1 for c in code if not c.isspace())
    features["v7_info_density"] = non_ws / max(len(non_empty), 1)
    
    # Line variety: how different are consecutive lines
    if len(non_empty) > 1:
        differences = []
        for i in range(1, len(non_empty)):
            l1, l2 = non_empty[i-1].strip(), non_empty[i].strip()
            # Simple diff: character overlap
            set1, set2 = set(l1), set(l2)
            if set1 or set2:
                jaccard = len(set1 & set2) / len(set1 | set2)
                differences.append(1 - jaccard)  # Higher = more different
        features["v7_line_variety"] = np.mean(differences) if differences else 0.0
    else:
        features["v7_line_variety"] = 0.0
    
    # Nesting variance: inconsistency in indentation changes
    indents = []
    for line in non_empty:
        stripped = line.lstrip()
        if stripped:
            indents.append(len(line) - len(stripped))
    
    if len(indents) > 1:
        indent_changes = [abs(indents[i] - indents[i-1]) for i in range(1, len(indents))]
        features["v7_nesting_variance"] = np.std(indent_changes) if indent_changes else 0.0
    else:
        features["v7_nesting_variance"] = 0.0
    
    # Cognitive load: composite score
    # Based on: nested structures, long lines, dense code
    long_lines = sum(1 for l in non_empty if len(l) > 80)
    deep_nesting = sum(1 for i in indents if i > 12)
    
    features["v7_cognitive_load"] = (
        0.3 * features["v7_visual_complexity"] +
        0.3 * (long_lines / max(len(non_empty), 1)) +
        0.2 * (deep_nesting / max(len(non_empty), 1)) +
        0.2 * features["v7_info_density"] / 100  # Normalize
    )
    
    return features


# ============================================================================
# MICRO-TEMPORAL PATTERNS
# ============================================================================
def extract_temporal_features(code: str, lines: List[str]) -> Dict[str, float]:
    """
    Micro-temporal patterns: rhythm and flow of code.
    Humans have more irregular "breathing" patterns in code.
    """
    features = {}
    
    non_empty = [l for l in lines if l.strip()]
    if len(non_empty) < 3:
        return {
            "v7_length_autocorr": 0.0,
            "v7_rhythm_score": 0.0,
            "v7_burst_ratio": 0.0,
            "v7_pause_pattern": 0.0,
        }
    
    # Line length autocorrelation (similarity between consecutive lines)
    lengths = [len(l) for l in non_empty]
    if len(lengths) > 1:
        mean_len = np.mean(lengths)
        autocorr = np.corrcoef(lengths[:-1], lengths[1:])[0, 1]
        features["v7_length_autocorr"] = float(autocorr) if not np.isnan(autocorr) else 0.0
    else:
        features["v7_length_autocorr"] = 0.0
    
    # Rhythm score: regularity of line length patterns
    if len(lengths) > 2:
        diffs = [abs(lengths[i] - lengths[i-1]) for i in range(1, len(lengths))]
        features["v7_rhythm_score"] = 1.0 / (1.0 + np.std(diffs))  # Higher = more regular
    else:
        features["v7_rhythm_score"] = 0.0
    
    # Burst ratio: clusters of short vs long lines
    median_len = np.median(lengths)
    short_streak, long_streak = 0, 0
    max_short, max_long = 0, 0
    
    for length in lengths:
        if length < median_len:
            short_streak += 1
            long_streak = 0
            max_short = max(max_short, short_streak)
        else:
            long_streak += 1
            short_streak = 0
            max_long = max(max_long, long_streak)
    
    features["v7_burst_ratio"] = max_short / max(max_long, 1)
    
    # Pause pattern: blank lines distribution
    blank_positions = [i for i, l in enumerate(lines) if not l.strip()]
    if len(blank_positions) > 1 and len(lines) > 1:
        gaps = [blank_positions[i] - blank_positions[i-1] for i in range(1, len(blank_positions))]
        features["v7_pause_pattern"] = np.std(gaps) / max(np.mean(gaps), 1) if gaps else 0.0
    else:
        features["v7_pause_pattern"] = 0.0
    
    return features


# ============================================================================
# COMPRESSION-BASED FEATURES
# ============================================================================
def extract_compression_features(code: str) -> Dict[str, float]:
    """
    Compression-based features.
    AI code tends to be more compressible due to repetition.
    """
    features = {}
    
    if not code or len(code) < 50:
        return {
            "v7_global_compress_ratio": 0.0,
            "v7_block_compress_variance": 0.0,
            "v7_local_redundancy": 0.0,
            "v7_predictability": 0.0,
        }
    
    # Global compression ratio
    try:
        compressed = zlib.compress(code.encode('utf-8', errors='ignore'), level=9)
        features["v7_global_compress_ratio"] = len(compressed) / len(code)
    except:
        features["v7_global_compress_ratio"] = 1.0
    
    # Block compression variance (compress different parts)
    lines = code.split('\n')
    if len(lines) >= 4:
        block_size = max(len(lines) // 4, 1)
        block_ratios = []
        
        for i in range(4):
            start = i * block_size
            end = start + block_size
            block = '\n'.join(lines[start:end])
            if len(block) > 10:
                try:
                    comp = zlib.compress(block.encode('utf-8', errors='ignore'), level=6)
                    block_ratios.append(len(comp) / len(block))
                except:
                    pass
        
        features["v7_block_compress_variance"] = np.std(block_ratios) if block_ratios else 0.0
    else:
        features["v7_block_compress_variance"] = 0.0
    
    # Local redundancy: repeated substrings
    n = len(code)
    repeated_chars = 0
    for i in range(1, min(n, 1000)):  # Check first 1000 chars
        if code[i] == code[i-1]:
            repeated_chars += 1
    features["v7_local_redundancy"] = repeated_chars / min(n, 1000)
    
    # Predictability: how often next char is predictable
    # Using simple bigram model
    if len(code) > 100:
        bigram_counts = Counter(code[i:i+2] for i in range(len(code)-1))
        char_counts = Counter(code[:-1])
        
        predictability = 0
        for bigram, count in bigram_counts.items():
            first_char = bigram[0]
            if char_counts[first_char] > 0:
                prob = count / char_counts[first_char]
                predictability += prob * prob  # Higher prob = more predictable
        
        features["v7_predictability"] = predictability / max(len(bigram_counts), 1)
    else:
        features["v7_predictability"] = 0.0
    
    return features


# ============================================================================
# WHITESPACE FORENSICS (EXPANDED)
# ============================================================================
def extract_whitespace_forensics(code: str, lines: List[str]) -> Dict[str, float]:
    """
    Expanded whitespace forensics.
    Whitespace patterns are very discriminative for human vs AI.
    """
    features = {}
    
    non_empty = [l for l in lines if l.strip()]
    if not non_empty:
        return {
            "v7_indent_entropy": 0.0,
            "v7_ws_anomaly_score": 0.0,
            "v7_tab_consistency": 0.0,
            "v7_trailing_ws_pattern": 0.0,
            "v7_mixed_indent_blocks": 0.0,
            "v7_indent_multiple_score": 0.0,
        }
    
    # Indent entropy: diversity of indentation levels
    indents = []
    for line in non_empty:
        stripped = line.lstrip()
        if stripped:
            indents.append(len(line) - len(stripped))
    
    features["v7_indent_entropy"] = entropy(indents) if indents else 0.0
    
    # Whitespace anomaly score: unusual whitespace patterns
    anomalies = 0
    for line in non_empty:
        # Multiple spaces not at start
        if re.search(r'[^\s]  +[^\s]', line):
            anomalies += 1
        # Tab after spaces
        if re.search(r' \t', line):
            anomalies += 1
        # Trailing whitespace
        if line != line.rstrip():
            anomalies += 0.5
    
    features["v7_ws_anomaly_score"] = anomalies / max(len(non_empty), 1)
    
    # Tab consistency: how consistently tabs are used
    lines_with_tab = sum(1 for l in non_empty if '\t' in l)
    lines_with_spaces = sum(1 for l in non_empty if l.startswith(' '))
    
    if lines_with_tab + lines_with_spaces > 0:
        features["v7_tab_consistency"] = max(lines_with_tab, lines_with_spaces) / (lines_with_tab + lines_with_spaces)
    else:
        features["v7_tab_consistency"] = 1.0
    
    # Trailing whitespace pattern: is it consistent?
    trailing = [1 if l != l.rstrip() else 0 for l in non_empty]
    if trailing:
        features["v7_trailing_ws_pattern"] = np.std(trailing)  # 0 = consistent (all or none)
    else:
        features["v7_trailing_ws_pattern"] = 0.0
    
    # Mixed indent blocks: blocks that mix tabs and spaces
    mixed_blocks = 0
    current_block_has_tab = False
    current_block_has_space = False
    
    for i, line in enumerate(non_empty):
        indent_part = line[:len(line) - len(line.lstrip())]
        has_tab = '\t' in indent_part
        has_space = ' ' in indent_part
        
        if i == 0 or indents[i] == 0:
            # New block
            if current_block_has_tab and current_block_has_space:
                mixed_blocks += 1
            current_block_has_tab = has_tab
            current_block_has_space = has_space
        else:
            current_block_has_tab = current_block_has_tab or has_tab
            current_block_has_space = current_block_has_space or has_space
    
    features["v7_mixed_indent_blocks"] = mixed_blocks / max(len(non_empty) // 5, 1)
    
    # Indent multiple score: are indents multiples of 2 or 4?
    if indents:
        non_zero_indents = [i for i in indents if i > 0]
        if non_zero_indents:
            mult_4 = sum(1 for i in non_zero_indents if i % 4 == 0)
            mult_2 = sum(1 for i in non_zero_indents if i % 2 == 0)
            features["v7_indent_multiple_score"] = max(mult_4, mult_2) / len(non_zero_indents)
        else:
            features["v7_indent_multiple_score"] = 1.0
    else:
        features["v7_indent_multiple_score"] = 1.0
    
    return features


# ============================================================================
# STATEMENT PATTERNS
# ============================================================================
def extract_statement_features(code: str, lines: List[str]) -> Dict[str, float]:
    """
    Statement-level patterns.
    """
    features = {}
    
    non_empty = [l.strip() for l in lines if l.strip()]
    if not non_empty:
        return {
            "v7_stmt_length_entropy": 0.0,
            "v7_stmt_end_diversity": 0.0,
            "v7_single_stmt_lines": 0.0,
            "v7_multi_stmt_lines": 0.0,
        }
    
    # Statement length entropy
    stmt_lengths = [len(l) for l in non_empty]
    features["v7_stmt_length_entropy"] = entropy(stmt_lengths)
    
    # Statement end diversity (what chars end statements)
    ends = [l[-1] if l else '' for l in non_empty]
    features["v7_stmt_end_diversity"] = len(set(ends)) / max(len(ends), 1)
    
    # Single vs multi statement lines
    single_stmt = sum(1 for l in non_empty if l.count(';') <= 1)
    multi_stmt = sum(1 for l in non_empty if l.count(';') > 1)
    
    features["v7_single_stmt_lines"] = single_stmt / max(len(non_empty), 1)
    features["v7_multi_stmt_lines"] = multi_stmt / max(len(non_empty), 1)
    
    return features


# ============================================================================
# MAIN EXTRACTION FUNCTION
# ============================================================================
def extract_v7_features(code: str) -> Dict[str, float]:
    """Extract all V7 features from code."""
    if not isinstance(code, str):
        code = ""
    
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    lines = code.split("\n")
    
    features = {}
    
    # Character entropy
    features.update(extract_char_entropy_features(code))
    
    # Cognitive complexity
    features.update(extract_cognitive_features(code, lines))
    
    # Temporal patterns
    features.update(extract_temporal_features(code, lines))
    
    # Compression features
    features.update(extract_compression_features(code))
    
    # Whitespace forensics
    features.update(extract_whitespace_forensics(code, lines))
    
    # Statement patterns
    features.update(extract_statement_features(code, lines))
    
    return features


# ============================================================================
# MAIN
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Add V7 features to existing parquet")
    parser.add_argument("--input", required=True, help="Input features parquet (V6)")
    parser.add_argument("--original_data", required=True, help="Original data with code column")
    parser.add_argument("--output", required=True, help="Output features parquet (V7)")
    args = parser.parse_args()
    
    print("=" * 60)
    print("FEATURE EXTRACTION V7 ADDON")
    print("=" * 60)
    
    # Load existing features
    print(f"\n📖 Loading existing features: {args.input}")
    df_features = pd.read_parquet(args.input)
    print(f"   Shape: {df_features.shape}")
    
    # Load original data with code
    print(f"\n📖 Loading original data: {args.original_data}")
    df_original = pd.read_parquet(args.original_data)
    print(f"   Shape: {df_original.shape}")
    
    # Check for code column
    if 'code' not in df_original.columns:
        raise ValueError("Original data must have 'code' column")
    
    # Extract V7 features
    print(f"\n🔧 Extracting V7 features from {len(df_original)} samples...")
    v7_features = []
    
    for i, row in df_original.iterrows():
        if (i + 1) % 5000 == 0:
            print(f"   Processed {i + 1}/{len(df_original)}...")
        
        code = str(row.get('code', '')) if pd.notna(row.get('code', '')) else ""
        feats = extract_v7_features(code)
        v7_features.append(feats)
    
    df_v7 = pd.DataFrame(v7_features)
    print(f"   V7 features extracted: {df_v7.shape[1]}")
    
    # Merge with existing features
    print(f"\n🔗 Merging with existing features...")
    
    # Make sure indices align
    df_v7.index = df_features.index
    
    # Add V7 columns to existing dataframe
    for col in df_v7.columns:
        df_features[col] = df_v7[col].values
    
    # Save
    print(f"\n💾 Saving: {args.output}")
    df_features.to_parquet(args.output, index=False)
    
    print(f"\n✅ Done!")
    print(f"   Total features: {df_features.shape[1]}")
    print(f"   V7 features added: {df_v7.shape[1]}")
    
    # List new features
    print(f"\n📋 New V7 features:")
    for col in sorted(df_v7.columns):
        print(f"   - {col}")


if __name__ == "__main__":
    main()
