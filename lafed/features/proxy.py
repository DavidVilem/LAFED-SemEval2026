#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_features_v8_perplexity_proxy.py

===============================================================================
FEATURES DE SEGUNDA GENERACIÓN BASADAS EN LITERATURA CIENTÍFICA
===============================================================================

Basado en:
1. Xu & Sheng (AAAI 2024): "Detecting AI-Generated Code Using Perplexity"
   - Perplexity variation across lines
   - Burstiness
   
2. GPTZero methodology:
   - Perplexity (predictability)
   - Burstiness (variation in patterns)
   
3. Stylometry research (Jagiellonian 2025):
   - N-gram based features
   - Grammatical standardization
   - Lexical diversity metrics

4. DetectGPT (Mitchell et al. 2023):
   - Probability curvature
   - Perturbation sensitivity

OBJETIVO: Crear features que capturen la "predictibilidad" del código
SIN necesitar un modelo de lenguaje.

PROXY FEATURES PARA PERPLEXITY:
===============================
Ya que no podemos calcular perplexity real sin un LLM, usamos proxies:

1. N-gram uniqueness: Código AI tiene más n-gramas repetidos
2. Local entropy variance: Código AI tiene entropy más uniforme
3. Fano factor: variance/mean de métricas por línea
4. Token transition entropy: Cómo de predecible son las transiciones
5. Structural regularity: Código AI tiene estructura más regular

PROXY FEATURES PARA BURSTINESS:
===============================
1. Line length Fano: variance(len)/mean(len) por líneas
2. Token count Fano: variance/mean de tokens por línea
3. Indent change burstiness: Cambios de indentación "en ráfagas"
4. Consecutive line similarity: Código AI más auto-similar

"""

import re
import math
import zlib
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Set
import argparse

import numpy as np
import pandas as pd


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def entropy(vals: List) -> float:
    """Shannon entropy."""
    if not vals:
        return 0.0
    cnt = Counter(vals)
    n = len(vals)
    probs = [v / n for v in cnt.values()]
    return float(-sum(p * math.log2(p) if p > 0 else 0 for p in probs))


def safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def fano_factor(values: List[float]) -> float:
    """
    Fano factor: variance / mean
    Higher = more bursty/variable (human-like)
    Lower = more uniform (AI-like)
    """
    if not values or len(values) < 2:
        return 0.0
    mean_val = np.mean(values)
    if mean_val == 0:
        return 0.0
    var_val = np.var(values)
    return var_val / mean_val


def coefficient_of_variation(values: List[float]) -> float:
    """CV = std / mean. Higher = more variable."""
    if not values or len(values) < 2:
        return 0.0
    mean_val = np.mean(values)
    if mean_val == 0:
        return 0.0
    return np.std(values) / mean_val


# ============================================================================
# PERPLEXITY PROXY FEATURES
# ============================================================================
def extract_perplexity_proxy_features(code: str, lines: List[str]) -> Dict[str, float]:
    """
    Features that approximate perplexity without using an LLM.
    
    Key insight from Xu & Sheng (2024):
    - AI code has LOWER and MORE UNIFORM perplexity
    - We proxy this with n-gram statistics and entropy
    """
    features = {}
    
    non_empty = [l.strip() for l in lines if l.strip()]
    tokens = re.findall(r'\S+', code)
    
    if len(non_empty) < 3 or len(tokens) < 10:
        return {
            "v8_ngram_uniqueness_1": 0.0,
            "v8_ngram_uniqueness_2": 0.0,
            "v8_ngram_uniqueness_3": 0.0,
            "v8_token_entropy": 0.0,
            "v8_line_entropy_variance": 0.0,
            "v8_line_entropy_mean": 0.0,
            "v8_char_transition_entropy": 0.0,
            "v8_local_predictability": 0.0,
        }
    
    # === N-gram uniqueness ratios ===
    # AI code tends to have MORE repeated n-grams (lower uniqueness)
    
    # Unigram uniqueness
    unigram_cnt = Counter(tokens)
    features["v8_ngram_uniqueness_1"] = len(unigram_cnt) / len(tokens) if tokens else 0
    
    # Bigram uniqueness
    if len(tokens) >= 2:
        bigrams = [tuple(tokens[i:i+2]) for i in range(len(tokens)-1)]
        bigram_cnt = Counter(bigrams)
        features["v8_ngram_uniqueness_2"] = len(bigram_cnt) / len(bigrams)
    else:
        features["v8_ngram_uniqueness_2"] = 0.0
    
    # Trigram uniqueness
    if len(tokens) >= 3:
        trigrams = [tuple(tokens[i:i+3]) for i in range(len(tokens)-2)]
        trigram_cnt = Counter(trigrams)
        features["v8_ngram_uniqueness_3"] = len(trigram_cnt) / len(trigrams)
    else:
        features["v8_ngram_uniqueness_3"] = 0.0
    
    # === Token entropy ===
    features["v8_token_entropy"] = entropy(tokens)
    
    # === Line-level entropy variance ===
    # AI has more UNIFORM entropy across lines
    line_entropies = []
    for line in non_empty:
        line_tokens = re.findall(r'\S+', line)
        if len(line_tokens) >= 2:
            line_entropies.append(entropy(line_tokens))
    
    if line_entropies:
        features["v8_line_entropy_variance"] = np.var(line_entropies)
        features["v8_line_entropy_mean"] = np.mean(line_entropies)
    else:
        features["v8_line_entropy_variance"] = 0.0
        features["v8_line_entropy_mean"] = 0.0
    
    # === Character transition entropy ===
    # How predictable are character-to-character transitions
    if len(code) >= 10:
        char_transitions = [code[i:i+2] for i in range(len(code)-1)]
        features["v8_char_transition_entropy"] = entropy(char_transitions)
    else:
        features["v8_char_transition_entropy"] = 0.0
    
    # === Local predictability score ===
    # Measure how similar consecutive lines are
    # AI code has MORE similar consecutive lines
    if len(non_empty) >= 2:
        similarities = []
        for i in range(1, len(non_empty)):
            l1_tokens = set(re.findall(r'\S+', non_empty[i-1]))
            l2_tokens = set(re.findall(r'\S+', non_empty[i]))
            if l1_tokens or l2_tokens:
                jaccard = len(l1_tokens & l2_tokens) / len(l1_tokens | l2_tokens)
                similarities.append(jaccard)
        features["v8_local_predictability"] = np.mean(similarities) if similarities else 0
    else:
        features["v8_local_predictability"] = 0.0
    
    return features


# ============================================================================
# BURSTINESS FEATURES
# ============================================================================
def extract_burstiness_features(code: str, lines: List[str]) -> Dict[str, float]:
    """
    Burstiness: How variable/irregular is the code?
    
    Key insight from GPTZero:
    - Human text has HIGHER burstiness (more variation)
    - AI text has LOWER burstiness (more uniform)
    """
    features = {}
    
    non_empty = [l for l in lines if l.strip()]
    
    if len(non_empty) < 3:
        return {
            "v8_line_length_fano": 0.0,
            "v8_token_count_fano": 0.0,
            "v8_indent_change_fano": 0.0,
            "v8_burstiness_score": 0.0,
            "v8_length_autocorr": 0.0,
            "v8_streak_ratio": 0.0,
        }
    
    # === Line length Fano factor ===
    line_lengths = [len(l) for l in non_empty]
    features["v8_line_length_fano"] = fano_factor(line_lengths)
    
    # === Token count Fano factor ===
    token_counts = [len(re.findall(r'\S+', l)) for l in non_empty]
    features["v8_token_count_fano"] = fano_factor(token_counts)
    
    # === Indent change Fano ===
    indents = []
    for line in non_empty:
        stripped = line.lstrip()
        if stripped:
            indents.append(len(line) - len(stripped))
    
    if len(indents) >= 2:
        indent_changes = [abs(indents[i] - indents[i-1]) for i in range(1, len(indents))]
        features["v8_indent_change_fano"] = fano_factor(indent_changes)
    else:
        features["v8_indent_change_fano"] = 0.0
    
    # === Combined burstiness score ===
    # Higher = more human-like
    features["v8_burstiness_score"] = (
        0.4 * coefficient_of_variation(line_lengths) +
        0.3 * coefficient_of_variation(token_counts) +
        0.3 * features["v8_indent_change_fano"]
    )
    
    # === Length autocorrelation ===
    # AI code has HIGHER autocorrelation (more predictable lengths)
    if len(line_lengths) > 2:
        autocorr = np.corrcoef(line_lengths[:-1], line_lengths[1:])[0, 1]
        features["v8_length_autocorr"] = float(autocorr) if not np.isnan(autocorr) else 0
    else:
        features["v8_length_autocorr"] = 0.0
    
    # === Streak ratio ===
    # Count streaks of similar-length lines (AI has more streaks)
    median_len = np.median(line_lengths)
    streaks = 0
    current_streak = 1
    max_streak = 1
    
    for i in range(1, len(line_lengths)):
        # Same "category" (above/below median)
        same_cat = (line_lengths[i] >= median_len) == (line_lengths[i-1] >= median_len)
        if same_cat:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            if current_streak >= 3:
                streaks += 1
            current_streak = 1
    
    features["v8_streak_ratio"] = max_streak / len(line_lengths)
    
    return features


# ============================================================================
# STRUCTURAL REGULARITY FEATURES
# ============================================================================
def extract_structural_regularity_features(code: str, lines: List[str]) -> Dict[str, float]:
    """
    AI code tends to have MORE regular structure.
    """
    features = {}
    
    non_empty = [l for l in lines if l.strip()]
    
    if len(non_empty) < 3:
        return {
            "v8_block_regularity": 0.0,
            "v8_spacing_uniformity": 0.0,
            "v8_statement_length_cv": 0.0,
            "v8_structure_entropy": 0.0,
            "v8_pattern_repetition": 0.0,
        }
    
    # === Block regularity ===
    # How uniform are the sizes of code "blocks" (groups of lines at same indent)
    block_sizes = []
    current_block = 1
    last_indent = 0
    
    for line in non_empty:
        stripped = line.lstrip()
        if stripped:
            indent = len(line) - len(stripped)
            if indent == last_indent:
                current_block += 1
            else:
                block_sizes.append(current_block)
                current_block = 1
                last_indent = indent
    
    block_sizes.append(current_block)
    
    if len(block_sizes) >= 2:
        features["v8_block_regularity"] = 1.0 / (1.0 + coefficient_of_variation(block_sizes))
    else:
        features["v8_block_regularity"] = 1.0
    
    # === Spacing uniformity ===
    # Count spaces between tokens on each line
    space_counts = []
    for line in non_empty:
        spaces = len(re.findall(r' +', line))
        space_counts.append(spaces)
    
    if space_counts:
        features["v8_spacing_uniformity"] = 1.0 / (1.0 + coefficient_of_variation(space_counts))
    else:
        features["v8_spacing_uniformity"] = 1.0
    
    # === Statement length CV ===
    stmt_lengths = [len(l.strip()) for l in non_empty]
    features["v8_statement_length_cv"] = coefficient_of_variation(stmt_lengths)
    
    # === Structure entropy ===
    # Based on line "types" (empty, comment, code)
    line_types = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            line_types.append('E')  # Empty
        elif stripped.startswith(('#', '//', '/*', '*')):
            line_types.append('C')  # Comment
        else:
            line_types.append('X')  # Code
    
    features["v8_structure_entropy"] = entropy(line_types)
    
    # === Pattern repetition ===
    # Count repeated 3-line patterns
    if len(non_empty) >= 6:
        line_hashes = [hash(l.strip()[:20]) for l in non_empty]  # First 20 chars
        triplets = [tuple(line_hashes[i:i+3]) for i in range(len(line_hashes)-2)]
        triplet_cnt = Counter(triplets)
        repeated = sum(1 for v in triplet_cnt.values() if v > 1)
        features["v8_pattern_repetition"] = repeated / len(triplets) if triplets else 0
    else:
        features["v8_pattern_repetition"] = 0.0
    
    return features


# ============================================================================
# LEXICAL DIVERSITY (STYLOMETRY)
# ============================================================================
def extract_lexical_diversity_features(code: str) -> Dict[str, float]:
    """
    Lexical diversity features from stylometry.
    AI tends to have LOWER diversity (more repetitive vocabulary).
    """
    features = {}
    
    # Extract "words" (identifiers and keywords)
    words = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b', code)
    
    if len(words) < 10:
        return {
            "v8_type_token_ratio": 0.0,
            "v8_hapax_ratio": 0.0,
            "v8_yules_k": 0.0,
            "v8_simpsons_d": 0.0,
            "v8_honores_r": 0.0,
        }
    
    word_cnt = Counter(words)
    n_tokens = len(words)
    n_types = len(word_cnt)
    
    # Type-Token Ratio
    features["v8_type_token_ratio"] = n_types / n_tokens
    
    # Hapax ratio (words appearing once)
    hapax = sum(1 for v in word_cnt.values() if v == 1)
    features["v8_hapax_ratio"] = hapax / n_types if n_types > 0 else 0
    
    # Yule's K (lexical richness, lower = more diverse)
    freq_of_freq = Counter(word_cnt.values())
    m1 = n_tokens
    m2 = sum(f * (r ** 2) for r, f in freq_of_freq.items())
    
    if m1 > 0:
        yules_k = 10000 * (m2 - m1) / (m1 * m1)
        features["v8_yules_k"] = yules_k
    else:
        features["v8_yules_k"] = 0.0
    
    # Simpson's D (probability two random words are same)
    if n_tokens > 1:
        simpsons_d = sum(f * (f - 1) for f in word_cnt.values()) / (n_tokens * (n_tokens - 1))
        features["v8_simpsons_d"] = simpsons_d
    else:
        features["v8_simpsons_d"] = 0.0
    
    # Honore's R (vocabulary richness)
    if n_tokens > 0 and n_types > 0 and hapax > 0:
        try:
            honores_r = 100 * math.log(n_tokens) / (1 - hapax / n_types)
            features["v8_honores_r"] = min(honores_r, 10000)  # Cap
        except:
            features["v8_honores_r"] = 0.0
    else:
        features["v8_honores_r"] = 0.0
    
    return features


# ============================================================================
# COMPRESSION-BASED FEATURES
# ============================================================================
def extract_compression_features(code: str, lines: List[str]) -> Dict[str, float]:
    """
    Compression-based features.
    AI code tends to be MORE compressible (more patterns).
    """
    features = {}
    
    non_empty = [l for l in lines if l.strip()]
    
    if len(code) < 50:
        return {
            "v8_compression_ratio": 0.0,
            "v8_local_compression_var": 0.0,
            "v8_redundancy_score": 0.0,
        }
    
    # Global compression ratio
    try:
        compressed = zlib.compress(code.encode('utf-8'), level=6)
        features["v8_compression_ratio"] = len(compressed) / len(code)
    except:
        features["v8_compression_ratio"] = 1.0
    
    # Local compression variance (per-chunk compression)
    if len(non_empty) >= 6:
        chunk_size = max(len(non_empty) // 5, 3)
        local_ratios = []
        
        for i in range(0, len(non_empty), chunk_size):
            chunk = '\n'.join(non_empty[i:i+chunk_size])
            if len(chunk) >= 20:
                try:
                    comp_chunk = zlib.compress(chunk.encode('utf-8'), level=6)
                    local_ratios.append(len(comp_chunk) / len(chunk))
                except:
                    pass
        
        if len(local_ratios) >= 2:
            features["v8_local_compression_var"] = np.var(local_ratios)
        else:
            features["v8_local_compression_var"] = 0.0
    else:
        features["v8_local_compression_var"] = 0.0
    
    # Redundancy score (based on repeated substrings)
    if len(code) >= 100:
        # Count 10-char substrings that appear multiple times
        substrings = [code[i:i+10] for i in range(len(code)-9)]
        substr_cnt = Counter(substrings)
        repeated = sum(1 for v in substr_cnt.values() if v > 1)
        features["v8_redundancy_score"] = repeated / len(substrings)
    else:
        features["v8_redundancy_score"] = 0.0
    
    return features


# ============================================================================
# CONSISTENCY ANOMALY FEATURES (HUMAN MARKERS)
# ============================================================================
def extract_consistency_anomaly_features(code: str, lines: List[str]) -> Dict[str, float]:
    """
    Features that detect INCONSISTENCIES (human markers).
    AI tends to be MORE consistent.
    """
    features = {}
    
    non_empty = [l for l in lines if l.strip()]
    
    if len(non_empty) < 5:
        return {
            "v8_indent_inconsistency": 0.0,
            "v8_spacing_anomalies": 0.0,
            "v8_style_mixing": 0.0,
            "v8_naming_inconsistency": 0.0,
        }
    
    # === Indent inconsistency ===
    # Mix of tabs and spaces, irregular indentation
    lines_with_tab = sum(1 for l in non_empty if '\t' in l[:len(l) - len(l.lstrip())])
    lines_with_space = sum(1 for l in non_empty if l.startswith(' '))
    
    if lines_with_tab > 0 and lines_with_space > 0:
        # Mixing tabs and spaces = inconsistent (human-like)
        features["v8_indent_inconsistency"] = min(lines_with_tab, lines_with_space) / len(non_empty)
    else:
        features["v8_indent_inconsistency"] = 0.0
    
    # === Spacing anomalies ===
    anomalies = 0
    for line in non_empty:
        # Multiple spaces inside code
        if re.search(r'[^\s]  +[^\s]', line):
            anomalies += 1
        # Trailing whitespace
        if line != line.rstrip():
            anomalies += 0.5
        # Tab after spaces
        if re.search(r' \t', line):
            anomalies += 1
    
    features["v8_spacing_anomalies"] = anomalies / len(non_empty)
    
    # === Style mixing ===
    # Different brace styles, quote styles, etc.
    style_indicators = []
    
    # Brace style (same line vs next line)
    has_same_line_brace = bool(re.search(r'\)\s*\{', code))
    has_next_line_brace = bool(re.search(r'\)\s*\n\s*\{', code))
    if has_same_line_brace and has_next_line_brace:
        style_indicators.append(1)
    
    # Quote style mixing
    has_single = "'" in code
    has_double = '"' in code
    if has_single and has_double:
        # Check if they're mixed in similar contexts
        single_strings = len(re.findall(r"'[^']*'", code))
        double_strings = len(re.findall(r'"[^"]*"', code))
        if single_strings > 0 and double_strings > 0:
            ratio = min(single_strings, double_strings) / max(single_strings, double_strings)
            style_indicators.append(ratio)
    
    features["v8_style_mixing"] = np.mean(style_indicators) if style_indicators else 0.0
    
    # === Naming inconsistency ===
    identifiers = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b', code)
    if len(identifiers) >= 10:
        # Check for mixed naming conventions
        snake_case = sum(1 for i in identifiers if '_' in i and i.islower())
        camel_case = sum(1 for i in identifiers if re.match(r'^[a-z]+[A-Z]', i))
        
        if snake_case > 0 and camel_case > 0:
            features["v8_naming_inconsistency"] = min(snake_case, camel_case) / max(snake_case, camel_case)
        else:
            features["v8_naming_inconsistency"] = 0.0
    else:
        features["v8_naming_inconsistency"] = 0.0
    
    return features


# ============================================================================
# MAIN EXTRACTION
# ============================================================================
def extract_v8_features(code: str) -> Dict[str, float]:
    """Extract all V8 features."""
    if not isinstance(code, str):
        code = ""
    
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    lines = code.split("\n")
    
    features = {}
    
    # Perplexity proxies
    features.update(extract_perplexity_proxy_features(code, lines))
    
    # Burstiness
    features.update(extract_burstiness_features(code, lines))
    
    # Structural regularity
    features.update(extract_structural_regularity_features(code, lines))
    
    # Lexical diversity
    features.update(extract_lexical_diversity_features(code))
    
    # Compression
    features.update(extract_compression_features(code, lines))
    
    # Consistency anomalies
    features.update(extract_consistency_anomaly_features(code, lines))
    
    return features


# ============================================================================
# MAIN
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input features parquet")
    parser.add_argument("--original_data", required=True, help="Original data with code")
    parser.add_argument("--output", required=True, help="Output parquet")
    args = parser.parse_args()
    
    print("=" * 70)
    print("FEATURE EXTRACTION V8 - PERPLEXITY PROXY")
    print("=" * 70)
    print("Based on: Xu & Sheng (AAAI 2024), GPTZero, Stylometry")
    
    # Load
    print(f"\n📖 Loading: {args.input}")
    df_features = pd.read_parquet(args.input)
    print(f"   Shape: {df_features.shape}")
    
    print(f"\n📖 Loading: {args.original_data}")
    df_original = pd.read_parquet(args.original_data)
    print(f"   Shape: {df_original.shape}")
    
    # Extract
    print(f"\n🔧 Extracting V8 features...")
    v8_features = []
    
    for i, row in df_original.iterrows():
        if (i + 1) % 10000 == 0:
            print(f"   {i + 1}/{len(df_original)}...")
        
        code = str(row.get('code', '')) if pd.notna(row.get('code', '')) else ""
        feats = extract_v8_features(code)
        v8_features.append(feats)
    
    df_v8 = pd.DataFrame(v8_features)
    print(f"   V8 features: {df_v8.shape[1]}")
    
    # Merge
    print(f"\n🔗 Merging...")
    df_v8.index = df_features.index
    
    for col in df_v8.columns:
        df_features[col] = df_v8[col].values
    
    # Save
    print(f"\n💾 Saving: {args.output}")
    df_features.to_parquet(args.output, index=False)
    
    print(f"\n✅ Done!")
    print(f"   Total features: {df_features.shape[1]}")
    print(f"\n📋 New V8 features:")
    for col in sorted(df_v8.columns):
        print(f"   - {col}")


if __name__ == "__main__":
    main()
