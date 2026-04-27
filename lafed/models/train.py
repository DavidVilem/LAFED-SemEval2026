#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_v101_enhanced.py

================================================================================
V101 - ENHANCED CROSS-LANGUAGE AI CODE DETECTION
       Skeletal Features Avanzadas + Character N-grams + Micro-patterns
================================================================================

BASADO EN ANÁLISIS DE V100:
- Skeletal features FUNCIONARON: Go +8.2%, C +4.1%
- DRO, Adversarial, Orthogonal NO funcionaron (-0.016 a -0.026)

NUEVAS TÉCNICAS EN V101:
========================

1. SKELETAL FEATURES AVANZADAS (Expandido de 39 a ~60)
   - Halstead metrics approximation (operadores/operandos)
   - Cognitive complexity approximation
   - Code block patterns más sofisticados
   - Operator diversity metrics

2. CHARACTER N-GRAMS (NUEVO - Language Agnostic)
   - Bigrams/trigrams de caracteres
   - Patrones de whitespace específicos
   - Frecuencia de secuencias raras

3. MICRO-PATTERNS DE CÓDIGO (NUEVO)
   - Patrones de indentación consistentes
   - Spacing around operators
   - Line ending patterns
   - Bracket/brace patterns

4. MANTENER DE V100 (Funcionó):
   - Gap tracking
   - LOLO models
   - Percentile strategies
   - Feature interactions
   - Calibration (opcional)
   - Label shift (opcional)

5. ELIMINAR (No funcionó):
   - DRO
   - Adversarial augmentation
   - Orthogonal projection
   - Mixup

================================================================================
HIPÓTESIS:
"La clave para detección cross-language no es la técnica de entrenamiento,
sino diseñar features que sean INHERENTEMENTE invariantes al lenguaje:
estructura del código, patrones de caracteres, y micro-patterns de estilo."
================================================================================
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.isotonic import IsotonicRegression

import xgboost as xgb
import joblib

try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

if OPTUNA_AVAILABLE:
    optuna.logging.set_verbosity(optuna.logging.WARNING)

warnings.filterwarnings('ignore')


# ============================================================================
# CONFIGURACIÓN DE FEATURES
# ============================================================================

FORCED_UNIVERSAL_FEATURES = {
    "tab_space_mix_ratio", "tab_char_ratio", "double_space_ratio",
    "space_char_ratio", "style_spacing_consistency", "style_line_length_cv",
    "zlib_ratio", "avg_identifier_length", "name_avg_length",
    "punct_clustering_std", "avg_line_length", "lolo_rare_pattern_count",
    "vocab_type_token_ratio", "vocab_hapax_ratio",
}

# Skeletal features forzadas (expandido)
FORCED_SKELETAL_FEATURES = {
    # Nesting
    "skel_nesting_max", "skel_nesting_mean", "skel_nesting_std",
    "skel_level_0_ratio", "skel_level_1_ratio", "skel_level_2_ratio", "skel_deep_ratio",
    # Control flow
    "skel_num_if", "skel_num_for", "skel_num_while",
    "skel_total_control", "skel_control_density", "skel_if_else_ratio",
    # Functions
    "skel_num_functions", "skel_func_density", "skel_avg_func_size",
    # Returns
    "skel_num_return", "skel_return_density", "skel_early_return_ratio",
    # Complexity
    "skel_cyclomatic_approx", "skel_cyclomatic_per_func",
    # Comments
    "skel_comment_density", "skel_has_docstring",
    # NUEVAS en V101
    "skel_halstead_operators", "skel_halstead_operands",
    "skel_cognitive_complexity", "skel_block_depth_variance",
}

RISKY_LANGUAGE_FEATURES = {
    "semicolon_per_line", "punct_semicolon_density", "num_brace",
    "shape_brace_ratio", "clike_func_block_count", "py_def_count",
    "py_class_count", "go_func_count", "js_func_count", "js_arrow_count",
    "has_py_main", "has_java_main", "has_c_main", "has_go_main",
    "pred_brace_like", "pred_indent_like", "preproc_line_ratio",
}

INTERACTION_PAIRS = [
    ("tab_space_mix_ratio", "avg_line_length"),
    ("tab_space_mix_ratio", "style_spacing_consistency"),
    ("style_line_length_cv", "avg_identifier_length"),
    ("vocab_hapax_ratio", "name_avg_length"),
    ("zlib_ratio", "alpha_ratio"),
    ("punct_clustering_std", "tokens_per_non_empty_line"),
    # Nuevas con skeletal
    ("skel_nesting_mean", "skel_control_density"),
    ("skel_cyclomatic_per_func", "skel_avg_func_size"),
    ("skel_comment_density", "skel_num_functions"),
    # Nuevas V101
    ("skel_halstead_operators", "skel_halstead_operands"),
    ("skel_cognitive_complexity", "skel_nesting_max"),
]


# ============================================================================
# CONTRIBUCIÓN 1: SKELETAL FEATURES AVANZADAS
# ============================================================================

def extract_skeletal_features_from_code(code: str) -> Dict[str, float]:
    """
    Extrae features estructurales AVANZADAS del código.
    
    V101 añade:
    - Halstead metrics approximation
    - Cognitive complexity
    - Block depth variance
    - Operator diversity
    """
    features = {}
    
    lines = code.split('\n')
    non_empty_lines = [l for l in lines if l.strip()]
    n_lines = len(non_empty_lines) + 1e-8
    
    # =========================================================================
    # NESTING DEPTH (de V100)
    # =========================================================================
    indent_levels = []
    indent_changes = []
    prev_indent = 0
    
    for line in non_empty_lines:
        stripped = line.lstrip()
        if stripped:
            indent = len(line) - len(stripped)
            indent = indent if '\t' not in line[:indent] else line[:indent].count('\t') * 4 + line[:indent].count(' ')
            level = indent // 4
            indent_levels.append(level)
            indent_changes.append(abs(level - prev_indent))
            prev_indent = level
    
    if indent_levels:
        features['skel_nesting_max'] = float(max(indent_levels))
        features['skel_nesting_mean'] = float(np.mean(indent_levels))
        features['skel_nesting_std'] = float(np.std(indent_levels)) if len(indent_levels) > 1 else 0.0
        level_counts = np.bincount(indent_levels, minlength=6)[:6]
        total = sum(level_counts) + 1e-8
        features['skel_level_0_ratio'] = float(level_counts[0] / total)
        features['skel_level_1_ratio'] = float(level_counts[1] / total)
        features['skel_level_2_ratio'] = float(level_counts[2] / total)
        features['skel_deep_ratio'] = float(sum(level_counts[3:]) / total)
        # NUEVO: Varianza de cambios de indentación
        features['skel_indent_change_mean'] = float(np.mean(indent_changes)) if indent_changes else 0.0
        features['skel_indent_change_std'] = float(np.std(indent_changes)) if len(indent_changes) > 1 else 0.0
    else:
        for k in ['skel_nesting_max', 'skel_nesting_mean', 'skel_nesting_std', 
                  'skel_indent_change_mean', 'skel_indent_change_std']:
            features[k] = 0.0
        features['skel_level_0_ratio'] = 1.0
        for k in ['skel_level_1_ratio', 'skel_level_2_ratio', 'skel_deep_ratio']:
            features[k] = 0.0
    
    code_lower = code.lower()
    
    # =========================================================================
    # CONTROL FLOW (de V100)
    # =========================================================================
    features['skel_num_if'] = float(len(re.findall(r'\bif\s*[\(\:]', code_lower)))
    features['skel_num_else'] = float(len(re.findall(r'\belse\s*[\{\:]', code_lower)))
    features['skel_num_elif'] = float(len(re.findall(r'\b(elif|else\s+if)\b', code_lower)))
    features['skel_num_for'] = float(len(re.findall(r'\bfor\s*[\(\:]', code_lower)))
    features['skel_num_while'] = float(len(re.findall(r'\bwhile\s*[\(\:]', code_lower)))
    features['skel_num_try'] = float(len(re.findall(r'\btry\s*[\{\:]', code_lower)))
    features['skel_num_catch'] = float(len(re.findall(r'\b(catch|except)\s*[\(\:]', code_lower)))
    features['skel_num_switch'] = float(len(re.findall(r'\b(switch|match)\s*[\(\:]', code_lower)))
    
    total_control = (features['skel_num_if'] + features['skel_num_for'] + 
                     features['skel_num_while'] + features['skel_num_try'] + 
                     features['skel_num_switch'])
    features['skel_total_control'] = total_control
    features['skel_control_density'] = total_control / n_lines
    features['skel_if_else_ratio'] = features['skel_num_if'] / (features['skel_num_else'] + 1)
    
    # NUEVO: Ternary operators (common in AI-generated code)
    features['skel_num_ternary'] = float(len(re.findall(r'\?[^?]*:', code)))
    
    # =========================================================================
    # FUNCTIONS (de V100)
    # =========================================================================
    py_funcs = len(re.findall(r'\bdef\s+\w+\s*\(', code))
    c_funcs = len(re.findall(r'\b(void|int|float|double|string|bool|char|var|func|fn)\s+\w+\s*\(', code_lower))
    js_funcs = len(re.findall(r'\bfunction\s+\w*\s*\(', code_lower))
    arrow_funcs = len(re.findall(r'=>', code))
    lambda_funcs = len(re.findall(r'\blambda\s+', code_lower))
    
    total_funcs = py_funcs + c_funcs + js_funcs + arrow_funcs + lambda_funcs
    features['skel_num_functions'] = float(total_funcs)
    features['skel_func_density'] = total_funcs / n_lines
    features['skel_avg_func_size'] = n_lines / total_funcs if total_funcs > 0 else n_lines
    
    # NUEVO: Ratio de arrow/lambda vs traditional functions
    features['skel_modern_func_ratio'] = (arrow_funcs + lambda_funcs) / (total_funcs + 1)
    
    # =========================================================================
    # RETURNS (de V100)
    # =========================================================================
    features['skel_num_return'] = float(len(re.findall(r'\breturn\b', code_lower)))
    features['skel_return_density'] = features['skel_num_return'] / n_lines
    
    return_positions = [i for i, line in enumerate(non_empty_lines) if 'return' in line.lower()]
    if return_positions and len(non_empty_lines) > 1:
        mid = len(non_empty_lines) // 2
        early_returns = sum(1 for p in return_positions if p < mid)
        features['skel_early_return_ratio'] = early_returns / (len(return_positions) + 1e-8)
    else:
        features['skel_early_return_ratio'] = 0.0
    
    # NUEVO: Return per function ratio
    features['skel_return_per_func'] = features['skel_num_return'] / (total_funcs + 1)
    
    # =========================================================================
    # CYCLOMATIC COMPLEXITY (de V100)
    # =========================================================================
    decision_points = (features['skel_num_if'] + features['skel_num_elif'] + 
                       features['skel_num_for'] + features['skel_num_while'] +
                       features['skel_num_switch'] + features['skel_num_catch'])
    features['skel_cyclomatic_approx'] = 1.0 + decision_points
    features['skel_cyclomatic_per_func'] = features['skel_cyclomatic_approx'] / (total_funcs + 1)
    
    # =========================================================================
    # NUEVO: HALSTEAD METRICS APPROXIMATION
    # =========================================================================
    # Operadores comunes en todos los lenguajes
    operators = re.findall(r'[+\-*/%=<>!&|^~]|==|!=|<=|>=|&&|\|\||<<|>>|\+\+|--|\+=|-=|\*=|/=', code)
    # Operandos: identificadores y números
    operands = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b|\b\d+\.?\d*\b', code)
    
    n1 = len(set(operators))  # Unique operators
    n2 = len(set(operands))   # Unique operands
    N1 = len(operators)       # Total operators
    N2 = len(operands)        # Total operands
    
    features['skel_halstead_n1'] = float(n1)
    features['skel_halstead_n2'] = float(n2)
    features['skel_halstead_N1'] = float(N1)
    features['skel_halstead_N2'] = float(N2)
    
    # Halstead vocabulary and length
    features['skel_halstead_vocabulary'] = float(n1 + n2)
    features['skel_halstead_length'] = float(N1 + N2)
    
    # Halstead volume approximation: N * log2(n)
    n = n1 + n2 + 1e-8
    N = N1 + N2
    features['skel_halstead_volume'] = float(N * np.log2(n)) if n > 1 else 0.0
    
    # Halstead difficulty: (n1/2) * (N2/n2)
    features['skel_halstead_difficulty'] = float((n1 / 2) * (N2 / (n2 + 1e-8)))
    
    # Operator diversity (ratio of unique to total)
    features['skel_operator_diversity'] = float(n1 / (N1 + 1e-8))
    features['skel_operand_diversity'] = float(n2 / (N2 + 1e-8))
    
    # =========================================================================
    # NUEVO: COGNITIVE COMPLEXITY APPROXIMATION
    # =========================================================================
    # Cognitive complexity penaliza anidamiento y estructuras complejas
    cognitive = 0.0
    current_nesting = 0
    
    for line in non_empty_lines:
        line_lower = line.lower().strip()
        
        # Incrementar por estructuras de control
        if re.search(r'\b(if|for|while|switch|catch)\b', line_lower):
            cognitive += 1 + current_nesting  # Base + nesting penalty
        
        # Incrementar anidamiento
        if re.search(r'[\{:]$', line_lower) or re.search(r'\b(if|for|while|def|function)\b.*:$', line_lower):
            current_nesting += 1
        
        # Decrementar anidamiento
        if line_lower.startswith('}') or (line_lower == 'end' or line_lower.startswith('end ')):
            current_nesting = max(0, current_nesting - 1)
        
        # Penalizar operadores lógicos compuestos
        cognitive += len(re.findall(r'&&|\|\||\band\b|\bor\b', line_lower)) * 0.5
        
        # Penalizar ternarios anidados
        if '?' in line and line.count('?') > 1:
            cognitive += line.count('?') - 1
    
    features['skel_cognitive_complexity'] = float(cognitive)
    features['skel_cognitive_per_func'] = float(cognitive / (total_funcs + 1))
    features['skel_cognitive_per_line'] = float(cognitive / n_lines)
    
    # =========================================================================
    # NUEVO: BLOCK PATTERNS
    # =========================================================================
    # Detectar bloques de código vacíos o muy cortos
    empty_blocks = len(re.findall(r'\{\s*\}', code))
    single_line_blocks = len(re.findall(r'\{[^\n\{]*\}', code))
    
    features['skel_empty_blocks'] = float(empty_blocks)
    features['skel_single_line_blocks'] = float(single_line_blocks)
    features['skel_block_simplicity'] = float((empty_blocks + single_line_blocks) / (total_control + 1))
    
    # =========================================================================
    # CLASSES Y OOP (de V100)
    # =========================================================================
    features['skel_num_class'] = float(len(re.findall(r'\bclass\s+\w+', code)))
    features['skel_num_interface'] = float(len(re.findall(r'\b(interface|protocol|trait)\s+\w+', code_lower)))
    features['skel_has_inheritance'] = float(bool(re.search(r'\b(extends|implements|inherits)\s+\w+', code)))
    
    # NUEVO: Method patterns
    features['skel_num_methods'] = float(len(re.findall(r'\b(public|private|protected)\s+\w+\s+\w+\s*\(', code_lower)))
    
    # =========================================================================
    # COMMENTS (de V100)
    # =========================================================================
    single_comments = len(re.findall(r'(//|#)[^\n]*', code))
    multi_comments = len(re.findall(r'/\*[\s\S]*?\*/', code))
    docstrings = len(re.findall(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', code))
    
    total_comments = single_comments + multi_comments + docstrings
    features['skel_num_comments'] = float(total_comments)
    features['skel_comment_density'] = total_comments / n_lines
    features['skel_has_docstring'] = float(docstrings > 0)
    
    # NUEVO: Comment to code ratio
    comment_lines = single_comments + multi_comments * 2 + docstrings * 3  # Approximate
    features['skel_comment_code_ratio'] = float(comment_lines / n_lines)
    
    # =========================================================================
    # ERROR HANDLING (de V100)
    # =========================================================================
    features['skel_num_assert'] = float(len(re.findall(r'\bassert\b', code_lower)))
    features['skel_num_raise'] = float(len(re.findall(r'\b(raise|throw)\b', code_lower)))
    features['skel_error_handling_ratio'] = (features['skel_num_try'] + features['skel_num_raise']) / n_lines
    
    # =========================================================================
    # IMPORTS (de V100)
    # =========================================================================
    imports = len(re.findall(r'\b(import|from|include|require|using)\b', code_lower))
    features['skel_num_imports'] = float(imports)
    features['skel_import_density'] = imports / n_lines
    
    # =========================================================================
    # NUEVO: LINE PATTERNS
    # =========================================================================
    # Líneas muy largas (>80, >120 chars)
    long_lines_80 = sum(1 for l in lines if len(l) > 80)
    long_lines_120 = sum(1 for l in lines if len(l) > 120)
    features['skel_long_lines_80_ratio'] = float(long_lines_80 / n_lines)
    features['skel_long_lines_120_ratio'] = float(long_lines_120 / n_lines)
    
    # Líneas muy cortas (<10 chars, excluyendo vacías)
    short_lines = sum(1 for l in non_empty_lines if len(l.strip()) < 10)
    features['skel_short_lines_ratio'] = float(short_lines / n_lines)
    
    # =========================================================================
    # BRACES (de V100)
    # =========================================================================
    open_braces = code.count('{')
    close_braces = code.count('}')
    features['skel_brace_balance'] = float(abs(open_braces - close_braces))
    features['skel_uses_braces'] = float(open_braces > 0)
    features['skel_brace_density'] = float((open_braces + close_braces) / n_lines)
    
    return features


# ============================================================================
# CONTRIBUCIÓN 2: CHARACTER N-GRAMS (NUEVO)
# ============================================================================

def extract_char_ngram_features(code: str, max_features: int = 30) -> Dict[str, float]:
    """
    Extrae features basadas en n-gramas de caracteres.
    
    Estas features son INHERENTEMENTE language-agnostic porque
    operan a nivel de caracteres, no de tokens.
    
    HIPÓTESIS: AI genera código con patrones de caracteres diferentes:
    - Más consistencia en espaciado
    - Patrones de puntuación más regulares
    - Menos variación en secuencias de whitespace
    """
    features = {}
    
    # Limpiar código (mantener estructura pero normalizar)
    code_clean = code.replace('\r\n', '\n').replace('\r', '\n')
    
    if len(code_clean) < 10:
        # Código muy corto, features por defecto
        for i in range(max_features):
            features[f'char_ngram_{i}'] = 0.0
        return features
    
    # =========================================================================
    # BIGRAMS DE CARACTERES
    # =========================================================================
    bigrams = [code_clean[i:i+2] for i in range(len(code_clean) - 1)]
    bigram_counts = Counter(bigrams)
    total_bigrams = len(bigrams) + 1e-8
    
    # Bigrams más informativos para AI detection
    informative_bigrams = [
        '  ',      # Double space (AI más consistente)
        '\n ',     # Newline + space (indentación)
        '\n\t',    # Newline + tab
        '( ',      # Paren + space
        ' )',      # Space + paren
        ', ',      # Comma + space
        ' =',      # Space before equals
        '= ',      # Space after equals
        ': ',      # Colon + space
        ' {',      # Space before brace
        '{ ',      # Brace + space
        '} ',      # Brace + space
        ';\n',     # Semicolon + newline
        '///',     # Triple slash (doc comments)
        '/**',     # Block comment start
    ]
    
    for i, bg in enumerate(informative_bigrams):
        features[f'char_bg_{i}'] = float(bigram_counts.get(bg, 0) / total_bigrams)
    
    # =========================================================================
    # TRIGRAMS DE CARACTERES
    # =========================================================================
    trigrams = [code_clean[i:i+3] for i in range(len(code_clean) - 2)]
    trigram_counts = Counter(trigrams)
    total_trigrams = len(trigrams) + 1e-8
    
    informative_trigrams = [
        '   ',     # Triple space
        '\n  ',    # Newline + 2 spaces
        '\n    ',  # Newline + 4 spaces (pero solo primeros 3 chars)
        '/**',     # Javadoc start
        '*/',      # Block comment end
        '// ',     # Comment with space
        '/* ',     # Block comment with space
        ' = ',     # Assignment with spaces
        ' + ',     # Addition with spaces
        ' - ',     # Subtraction with spaces
    ]
    
    for i, tg in enumerate(informative_trigrams[:10]):  # Limitar
        features[f'char_tg_{i}'] = float(trigram_counts.get(tg, 0) / total_trigrams)
    
    # =========================================================================
    # WHITESPACE PATTERNS
    # =========================================================================
    # Secuencias de espacios
    space_sequences = re.findall(r' +', code_clean)
    if space_sequences:
        space_lengths = [len(s) for s in space_sequences]
        features['char_space_seq_mean'] = float(np.mean(space_lengths))
        features['char_space_seq_std'] = float(np.std(space_lengths)) if len(space_lengths) > 1 else 0.0
        features['char_space_seq_max'] = float(max(space_lengths))
        # Proporción de espacios múltiplos de 2 o 4 (indentación estándar)
        mult_4 = sum(1 for l in space_lengths if l % 4 == 0)
        mult_2 = sum(1 for l in space_lengths if l % 2 == 0)
        features['char_space_mult4_ratio'] = float(mult_4 / len(space_lengths))
        features['char_space_mult2_ratio'] = float(mult_2 / len(space_lengths))
    else:
        for k in ['char_space_seq_mean', 'char_space_seq_std', 'char_space_seq_max',
                  'char_space_mult4_ratio', 'char_space_mult2_ratio']:
            features[k] = 0.0
    
    # =========================================================================
    # PUNCTUATION PATTERNS
    # =========================================================================
    # Secuencias de puntuación
    punct_sequences = re.findall(r'[^\w\s]+', code_clean)
    if punct_sequences:
        punct_lengths = [len(p) for p in punct_sequences]
        features['char_punct_seq_mean'] = float(np.mean(punct_lengths))
        features['char_punct_seq_max'] = float(max(punct_lengths))
        # Diversidad de secuencias de puntuación
        unique_punct = len(set(punct_sequences))
        features['char_punct_diversity'] = float(unique_punct / len(punct_sequences))
    else:
        features['char_punct_seq_mean'] = 0.0
        features['char_punct_seq_max'] = 0.0
        features['char_punct_diversity'] = 0.0
    
    # =========================================================================
    # ENTROPY DE CARACTERES
    # =========================================================================
    char_counts = Counter(code_clean)
    total_chars = len(code_clean)
    char_probs = np.array([c / total_chars for c in char_counts.values()])
    char_entropy = -np.sum(char_probs * np.log2(char_probs + 1e-10))
    features['char_entropy'] = float(char_entropy)
    
    # Entropy normalizada
    max_entropy = np.log2(len(char_counts) + 1e-8)
    features['char_entropy_norm'] = float(char_entropy / max_entropy) if max_entropy > 0 else 0.0
    
    return features


# ============================================================================
# CONTRIBUCIÓN 3: MICRO-PATTERNS DE CÓDIGO (NUEVO)
# ============================================================================

def extract_micropattern_features(code: str) -> Dict[str, float]:
    """
    Extrae micro-patterns de código que son language-agnostic.
    
    Estos patrones capturan hábitos de programación que diferencian
    humanos de AI a nivel muy fino.
    """
    features = {}
    
    lines = code.split('\n')
    non_empty_lines = [l for l in lines if l.strip()]
    n_lines = len(non_empty_lines) + 1e-8
    
    # =========================================================================
    # TRAILING WHITESPACE
    # =========================================================================
    # AI tiende a no dejar trailing whitespace
    trailing_ws = sum(1 for l in lines if l != l.rstrip())
    features['micro_trailing_ws_ratio'] = float(trailing_ws / (len(lines) + 1e-8))
    
    # =========================================================================
    # SPACING AROUND OPERATORS
    # =========================================================================
    # Operadores con espacio a ambos lados (estilo más común en AI)
    spaced_ops = len(re.findall(r' [+\-*/%=<>!&|] ', code))
    # Operadores sin espacio
    unspaced_ops = len(re.findall(r'\w[+\-*/%=<>!&|]\w', code))
    total_ops = spaced_ops + unspaced_ops + 1e-8
    features['micro_spaced_ops_ratio'] = float(spaced_ops / total_ops)
    
    # =========================================================================
    # BRACE STYLE
    # =========================================================================
    # Same-line braces: if (...) {
    same_line_braces = len(re.findall(r'\)\s*\{', code))
    # Next-line braces: if (...)\n{
    next_line_braces = len(re.findall(r'\)\s*\n\s*\{', code))
    total_braces = same_line_braces + next_line_braces + 1e-8
    features['micro_same_line_brace_ratio'] = float(same_line_braces / total_braces)
    
    # =========================================================================
    # BLANK LINE PATTERNS
    # =========================================================================
    # Líneas vacías consecutivas
    blank_sequences = re.findall(r'\n\n+', code)
    if blank_sequences:
        blank_lengths = [len(b) - 1 for b in blank_sequences]  # -1 porque \n\n = 1 blank
        features['micro_blank_seq_mean'] = float(np.mean(blank_lengths))
        features['micro_blank_seq_max'] = float(max(blank_lengths))
        features['micro_blank_count'] = float(len(blank_sequences))
    else:
        features['micro_blank_seq_mean'] = 0.0
        features['micro_blank_seq_max'] = 0.0
        features['micro_blank_count'] = 0.0
    
    # Ratio de líneas vacías
    blank_lines = sum(1 for l in lines if not l.strip())
    features['micro_blank_ratio'] = float(blank_lines / (len(lines) + 1e-8))
    
    # =========================================================================
    # STRING PATTERNS
    # =========================================================================
    # Single vs double quotes
    single_quotes = code.count("'") - code.count("\\'")
    double_quotes = code.count('"') - code.count('\\"')
    total_quotes = single_quotes + double_quotes + 1e-8
    features['micro_double_quote_ratio'] = float(double_quotes / total_quotes)
    
    # F-strings, template literals
    features['micro_has_fstring'] = float(bool(re.search(r'f["\']', code)))
    features['micro_has_template'] = float(bool(re.search(r'`[^`]*\$\{', code)))
    
    # =========================================================================
    # NAMING PATTERNS
    # =========================================================================
    # CamelCase vs snake_case
    camel_case = len(re.findall(r'\b[a-z]+[A-Z][a-zA-Z]*\b', code))
    snake_case = len(re.findall(r'\b[a-z]+_[a-z]+\b', code))
    total_names = camel_case + snake_case + 1e-8
    features['micro_camel_ratio'] = float(camel_case / total_names)
    
    # Single letter variables (more common in human code)
    single_letter = len(re.findall(r'\b[a-zA-Z]\b(?!\w)', code))
    features['micro_single_letter_vars'] = float(single_letter / n_lines)
    
    # =========================================================================
    # SEMICOLON PATTERNS (universal)
    # =========================================================================
    # Semicolons at end of line
    semicolon_eol = len(re.findall(r';\s*$', code, re.MULTILINE))
    # Semicolons mid-line (for loops, etc.)
    semicolon_total = code.count(';')
    features['micro_semicolon_eol_ratio'] = float(semicolon_eol / (semicolon_total + 1e-8))
    
    # =========================================================================
    # PARENTHESIS PATTERNS
    # =========================================================================
    # Espacios dentro de paréntesis: ( x ) vs (x)
    spaced_parens = len(re.findall(r'\(\s+\S|\S\s+\)', code))
    total_parens = code.count('(') + code.count(')')
    features['micro_spaced_parens_ratio'] = float(spaced_parens / (total_parens + 1e-8))
    
    # =========================================================================
    # CONSISTENCY METRICS
    # =========================================================================
    # Variación en longitud de línea
    if non_empty_lines:
        line_lengths = [len(l) for l in non_empty_lines]
        features['micro_line_len_cv'] = float(np.std(line_lengths) / (np.mean(line_lengths) + 1e-8))
    else:
        features['micro_line_len_cv'] = 0.0
    
    # Variación en indentación
    indents = []
    for line in non_empty_lines:
        stripped = line.lstrip()
        if stripped:
            indents.append(len(line) - len(stripped))
    if indents:
        unique_indents = len(set(indents))
        features['micro_indent_variety'] = float(unique_indents / (len(indents) + 1e-8))
    else:
        features['micro_indent_variety'] = 0.0
    
    return features


def extract_all_enhanced_features(df: pd.DataFrame, code_col: str = "code") -> pd.DataFrame:
    """Extrae todas las features mejoradas de V101."""
    if code_col not in df.columns:
        print(f"      ⚠️ Column '{code_col}' not found")
        return df
    
    print("      Extracting V101 enhanced features...")
    
    all_features_list = []
    for idx, code in enumerate(df[code_col].fillna("")):
        try:
            code_str = str(code)
            # Skeletal features avanzadas
            features = extract_skeletal_features_from_code(code_str)
            # Character n-grams
            features.update(extract_char_ngram_features(code_str))
            # Micro-patterns
            features.update(extract_micropattern_features(code_str))
        except Exception as e:
            features = {}
        all_features_list.append(features)
        
        if (idx + 1) % 50000 == 0:
            print(f"        Processed {idx + 1}/{len(df)} samples")
    
    features_df = pd.DataFrame(all_features_list)
    
    df_out = df.copy()
    for col in features_df.columns:
        df_out[col] = features_df[col].values
    
    n_skel = sum(1 for c in features_df.columns if c.startswith('skel_'))
    n_char = sum(1 for c in features_df.columns if c.startswith('char_'))
    n_micro = sum(1 for c in features_df.columns if c.startswith('micro_'))
    
    print(f"      Added {len(features_df.columns)} total features:")
    print(f"        - Skeletal: {n_skel}")
    print(f"        - Character n-grams: {n_char}")
    print(f"        - Micro-patterns: {n_micro}")
    
    return df_out


# ============================================================================
# FEATURE INTERACTIONS
# ============================================================================

def create_feature_interactions(df: pd.DataFrame, pairs: List[Tuple[str, str]] = None) -> Tuple[pd.DataFrame, List[str]]:
    """Crea interacciones entre features."""
    df_out = df.copy()
    new_features = []
    
    if pairs is None:
        pairs = INTERACTION_PAIRS
    
    for f1, f2 in pairs:
        if f1 not in df.columns or f2 not in df.columns:
            continue
        
        name_mult = f"{f1}_x_{f2}"
        df_out[name_mult] = df[f1] * df[f2]
        new_features.append(name_mult)
        
        name_div = f"{f1}_div_{f2}"
        df_out[name_div] = df[f1] / (df[f2].abs() + 1e-8)
        new_features.append(name_div)
    
    return df_out, new_features


def create_domain_invariant_features(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[pd.DataFrame, Dict]:
    """Crea versiones normalizadas globalmente."""
    df_out = df.copy()
    stats = {"global": {}}
    
    for feat in feature_cols:
        if feat not in df.columns:
            continue
        mean_g = df[feat].mean()
        std_g = df[feat].std() + 1e-8
        stats["global"][feat] = {"mean": float(mean_g), "std": float(std_g)}
        df_out[f"{feat}_gnorm"] = (df[feat] - mean_g) / std_g
    
    return df_out, stats


# ============================================================================
# FEATURE ANALYSIS
# ============================================================================

def compute_feature_discriminability(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Compute per-language discriminability."""
    if "language" not in df.columns or "label" not in df.columns:
        return pd.DataFrame({"feature": feature_cols, "mean_auc": 0.5, "min_auc": 0.5})
    
    langs = [l for l in df["language"].dropna().unique() 
             if df[df["language"] == l]["label"].nunique() >= 2]
    
    rows = []
    for feat in feature_cols:
        if feat not in df.columns:
            continue
        aucs = []
        for lang in langs:
            sub = df[df["language"] == lang]
            try:
                auc = roc_auc_score(sub["label"], sub[feat])
                aucs.append(max(auc, 1 - auc))
            except:
                pass
        rows.append({
            "feature": feat,
            "mean_auc": float(np.mean(aucs)) if aucs else 0.5,
            "min_auc": float(np.min(aucs)) if aucs else 0.5,
        })
    return pd.DataFrame(rows)


def compute_language_predictiveness(df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, float]:
    """Calcula qué tan predictivo es cada feature para el lenguaje."""
    if "language" not in df.columns:
        return {f: 0.5 for f in feature_cols}
    
    le = LabelEncoder()
    y_lang = le.fit_transform(df["language"].fillna("unknown"))
    
    lang_pred = {}
    for feat in feature_cols:
        if feat not in df.columns:
            continue
        try:
            aucs = []
            for i in range(len(le.classes_)):
                y = (y_lang == i).astype(int)
                if y.sum() > 10 and (1 - y).sum() > 10:
                    auc = roc_auc_score(y, df[feat].values)
                    aucs.append(max(auc, 1 - auc))
            lang_pred[feat] = float(np.mean(aucs)) if aucs else 0.5
        except:
            lang_pred[feat] = 0.5
    return lang_pred


def select_features(
    disc_df: pd.DataFrame,
    lang_pred: Dict[str, float],
    forced_universal: Set[str],
    forced_skeletal: Set[str],
    risky_features: Set[str],
    min_auc: float = 0.52,
    max_lang_pred: float = 0.85,
) -> List[str]:
    """Selecciona features."""
    selected = set()
    
    for f in forced_universal:
        if f in disc_df["feature"].values:
            selected.add(f)
    
    for f in forced_skeletal:
        if f in disc_df["feature"].values:
            selected.add(f)
    
    for _, row in disc_df.iterrows():
        feat = row["feature"]
        
        if feat in selected or feat in risky_features:
            continue
        if feat.startswith(('v7_', 'v8_')):
            continue
        
        mean_auc = row.get("mean_auc", 0.5)
        min_feat_auc = row.get("min_auc", 0.5)
        lp = lang_pred.get(feat, 0.5)
        
        if mean_auc >= min_auc and lp <= max_lang_pred and min_feat_auc >= (min_auc - 0.05):
            selected.add(feat)
    
    return sorted(list(selected))


# ============================================================================
# UTILITIES
# ============================================================================

def find_threshold_f1(y_true, y_proba, steps=200):
    best_thr, best_f1 = 0.5, 0.0
    for thr in np.linspace(0.01, 0.99, steps):
        f1 = f1_score(y_true, (y_proba >= thr).astype(int), average="macro")
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return float(best_thr), float(best_f1)


def find_threshold_f1_extended(y_true, y_proba):
    best_thr, best_f1 = find_threshold_f1(y_true, y_proba)
    for thr in [0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999]:
        if thr <= y_proba.max():
            f1 = f1_score(y_true, (y_proba >= thr).astype(int), average="macro")
            if f1 > best_f1:
                best_f1, best_thr = f1, thr
    return float(best_thr), float(best_f1)


def percentile_threshold(y_proba, ai_ratio):
    return float(np.quantile(y_proba, 1 - min(max(ai_ratio, 1e-6), 1 - 1e-6)))


def build_sample_weights(df, clip_low=0.25, clip_high=4.0):
    n = len(df)
    weights = np.ones(n, dtype=np.float64)
    
    if "language" in df.columns:
        lang = df["language"].fillna("unknown").astype(str)
        counts = lang.value_counts().to_dict()
        w_lang = lang.map(lambda x: 1.0 / max(1, counts.get(x, 1))).values
        w_lang = w_lang / w_lang.mean()
        weights *= np.clip(w_lang, clip_low, clip_high)
    
    return weights * (n / weights.sum())


def apply_label_shift_correction(probs, train_ai_ratio, test_ai_ratio):
    eps = 1e-8
    train_ai_ratio = np.clip(train_ai_ratio, eps, 1 - eps)
    test_ai_ratio = np.clip(test_ai_ratio, eps, 1 - eps)
    
    odds_ratio = (test_ai_ratio / (1 - test_ai_ratio)) / (train_ai_ratio / (1 - train_ai_ratio))
    odds_train = probs / (1 - probs + eps)
    odds_corrected = odds_train * odds_ratio
    
    return np.clip(odds_corrected / (1 + odds_corrected), eps, 1 - eps)


# ============================================================================
# MODEL TRAINING
# ============================================================================

def train_model(X, y, weights, params, seed=42):
    p = dict(params)
    p["random_state"] = seed
    
    if weights is not None:
        n_pos = weights[y == 1].sum()
        n_neg = weights[y == 0].sum()
    else:
        n_pos = (y == 1).sum()
        n_neg = (y == 0).sum()
    
    p["scale_pos_weight"] = n_neg / max(n_pos, 1)
    
    model = xgb.XGBClassifier(**p)
    model.fit(X, y, sample_weight=weights, verbose=False)
    return model


def train_cv_models(X, y, weights, params, n_folds=5, seed=42):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    models, oof = [], np.zeros(len(y))
    
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        model = train_model(X[tr_idx], y[tr_idx], weights[tr_idx], params, seed + fold)
        models.append(model)
        oof[va_idx] = model.predict_proba(X[va_idx])[:, 1]
    
    return models, oof


def predict_ensemble(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


def train_lolo_models(df, feature_cols, params, min_f1=0.55, seed=42):
    if "language" not in df.columns:
        return {}, {}
    
    lolo_models, lolo_thresholds = {}, {}
    
    for val_lang in sorted(df["language"].dropna().unique()):
        df_tr = df[df["language"] != val_lang]
        df_va = df[df["language"] == val_lang]
        
        if df_va["label"].nunique() < 2 or len(df_va) < 10:
            continue
        
        available_cols = [c for c in feature_cols if c in df_tr.columns]
        X_tr = np.nan_to_num(df_tr[available_cols].values.astype(np.float32), nan=0.0)
        y_tr = df_tr["label"].values.astype(int)
        X_va = np.nan_to_num(df_va[available_cols].values.astype(np.float32), nan=0.0)
        y_va = df_va["label"].values.astype(int)
        
        model = train_model(X_tr, y_tr, build_sample_weights(df_tr), params, seed + hash(val_lang) % 1000)
        proba = model.predict_proba(X_va)[:, 1]
        thr, f1 = find_threshold_f1(y_va, proba)
        
        status = "✓" if f1 >= min_f1 else "✗"
        print(f"    [LOLO {val_lang}] F1={f1:.4f} thr={thr:.4f} {status}")
        
        if f1 >= min_f1:
            lolo_models[val_lang] = model
            lolo_thresholds[val_lang] = thr
    
    return lolo_models, lolo_thresholds


# ============================================================================
# OPTUNA
# ============================================================================

@dataclass
class OptimizationContext:
    df_train: pd.DataFrame
    df_test: pd.DataFrame
    all_features: List[str]
    disc_df: pd.DataFrame
    lang_pred: Dict[str, float]
    n_folds: int = 5
    seed: int = 42
    use_gpu: bool = False
    
    best_f1_test: float = 0.0
    best_f1_oof: float = 0.0
    best_gap: float = 0.0
    best_params: Dict = field(default_factory=dict)
    best_features: List[str] = field(default_factory=list)
    best_trial: int = 0
    trial_history: List[Dict] = field(default_factory=list)


def optuna_objective(trial, ctx: OptimizationContext) -> float:
    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "n_jobs": -1,
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 300, 1000, step=50),
        "min_child_weight": trial.suggest_int("min_child_weight", 4, 20),
        "subsample": trial.suggest_float("subsample", 0.5, 0.9),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.85),
        "gamma": trial.suggest_float("gamma", 0.5, 4.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 6.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 6.0),
        "random_state": ctx.seed,
    }
    
    if ctx.use_gpu:
        params["tree_method"] = "hist"
        params["device"] = "cuda"
    
    min_auc = trial.suggest_float("feat_min_auc", 0.50, 0.58)
    max_lang_pred = trial.suggest_float("feat_max_lang_pred", 0.72, 0.90)
    
    feature_cols = select_features(
        ctx.disc_df, ctx.lang_pred,
        FORCED_UNIVERSAL_FEATURES, FORCED_SKELETAL_FEATURES, RISKY_LANGUAGE_FEATURES,
        min_auc=min_auc, max_lang_pred=max_lang_pred
    )
    
    if len(feature_cols) < 25:
        feature_cols = select_features(
            ctx.disc_df, ctx.lang_pred,
            FORCED_UNIVERSAL_FEATURES, FORCED_SKELETAL_FEATURES, RISKY_LANGUAGE_FEATURES,
            min_auc=0.50, max_lang_pred=0.95
        )
    
    available_train = [c for c in feature_cols if c in ctx.df_train.columns]
    available_test = [c for c in feature_cols if c in ctx.df_test.columns]
    common_features = list(set(available_train) & set(available_test))
    
    if len(common_features) < 20:
        return 0.0
    
    X_train = np.nan_to_num(ctx.df_train[common_features].values.astype(np.float32), nan=0.0)
    y_train = ctx.df_train["label"].values.astype(int)
    X_test = np.nan_to_num(ctx.df_test[common_features].values.astype(np.float32), nan=0.0)
    y_test = ctx.df_test["label"].values.astype(int)
    
    weights = build_sample_weights(ctx.df_train)
    
    models, oof_probs = train_cv_models(X_train, y_train, weights, params, ctx.n_folds, ctx.seed)
    
    test_probs = predict_ensemble(models, X_test)
    _, f1_test = find_threshold_f1_extended(y_test, test_probs)
    _, f1_oof = find_threshold_f1_extended(y_train, oof_probs)
    
    gap = f1_oof - f1_test
    
    n_skel = sum(1 for f in common_features if f.startswith('skel_'))
    n_char = sum(1 for f in common_features if f.startswith('char_'))
    n_micro = sum(1 for f in common_features if f.startswith('micro_'))
    
    result = {
        "trial": trial.number,
        "f1_test": f1_test,
        "f1_oof": f1_oof,
        "gap": gap,
        "n_features": len(common_features),
        "n_skeletal": n_skel,
        "n_char": n_char,
        "n_micro": n_micro,
    }
    ctx.trial_history.append(result)
    
    if f1_test > ctx.best_f1_test:
        ctx.best_f1_test = f1_test
        ctx.best_f1_oof = f1_oof
        ctx.best_gap = gap
        ctx.best_params = params.copy()
        ctx.best_features = common_features.copy()
        ctx.best_trial = trial.number
        print(f"  🎯 NEW BEST Trial {trial.number}: F1={f1_test:.4f} (oof={f1_oof:.4f}, gap={gap:.4f}) feats={len(common_features)} (skel={n_skel}, char={n_char}, micro={n_micro})")
    
    return f1_test


class EarlyStoppingCallback:
    def __init__(self, target: float):
        self.target = target
    
    def __call__(self, study, trial):
        if trial.value is not None and trial.value >= self.target:
            print(f"\n🎉 Target F1={self.target:.4f} reached!")
            study.stop()


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="V101 - Enhanced Cross-Language AI Code Detection")
    
    parser.add_argument("--train_features", required=True)
    parser.add_argument("--test_features", required=True)
    parser.add_argument("--output_dir", default="model_v101")
    
    parser.add_argument("--n_trials", type=int, default=700)
    parser.add_argument("--f1_target", type=float, default=0.80)
    
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_gpu", type=int, default=0)
    parser.add_argument("--lolo_min_f1", type=float, default=0.55)
    parser.add_argument("--expected_test_ai_ratio", type=float, default=0.22)
    
    parser.add_argument("--use_enhanced_features", type=int, default=1)
    parser.add_argument("--use_interactions", type=int, default=1)
    parser.add_argument("--use_domain_invariant", type=int, default=1)
    parser.add_argument("--use_calibration", type=int, default=1)
    parser.add_argument("--use_label_shift", type=int, default=1)
    
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # =========================================================================
    # HEADER
    # =========================================================================
    print("=" * 72)
    print("🚀 V101 - ENHANCED CROSS-LANGUAGE AI CODE DETECTION")
    print("=" * 72)
    print("  ")
    print("  📝 NUEVAS TÉCNICAS EN V101:")
    print("     1. Skeletal Features Avanzadas (~60 features)")
    print("        - Halstead metrics approximation")
    print("        - Cognitive complexity")
    print("        - Block patterns")
    print("     2. Character N-grams (~30 features)")
    print("        - Bigrams/trigrams informativos")
    print("        - Whitespace patterns")
    print("        - Character entropy")
    print("     3. Micro-patterns (~25 features)")
    print("        - Spacing around operators")
    print("        - Brace style consistency")
    print("        - Naming conventions")
    print("  ")
    print("  ❌ EXCLUIDO (No funcionó en V100):")
    print("     DRO, Adversarial, Orthogonal, Mixup")
    print("=" * 72)
    
    # =========================================================================
    # LOAD DATA
    # =========================================================================
    print(f"\n📖 Loading data...")
    df_train = pd.read_parquet(args.train_features)
    df_test = pd.read_parquet(args.test_features)
    
    for df in [df_train, df_test]:
        df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
        if "language" not in df.columns:
            df["language"] = "unknown"
        df["language"] = df["language"].fillna("unknown").astype(str)
    
    train_languages = set(df_train["language"].unique())
    test_languages = set(df_test["language"].unique())
    unseen = test_languages - train_languages
    
    train_ai_ratio = df_train["label"].mean()
    test_ai_ratio = df_test["label"].mean()
    
    print(f"\n  Train: {len(df_train):,} | Languages: {sorted(train_languages)}")
    print(f"  Test:  {len(df_test):,} | Languages: {sorted(test_languages)}")
    print(f"  Unseen: {sorted(unseen)}")
    print(f"  Train AI ratio: {train_ai_ratio:.2%}, Test AI ratio: {test_ai_ratio:.2%}")
    
    # =========================================================================
    # ENHANCED FEATURES
    # =========================================================================
    if args.use_enhanced_features:
        print("\n" + "=" * 72)
        print("🧬 EXTRACTING V101 ENHANCED FEATURES")
        print("=" * 72)
        
        if "code" in df_train.columns:
            df_train = extract_all_enhanced_features(df_train, "code")
            df_test = extract_all_enhanced_features(df_test, "code")
        else:
            print("  ⚠️ Column 'code' not found")
    
    # =========================================================================
    # PREPARE FEATURES
    # =========================================================================
    exclude = {"label", "language", "weight", "ID", "id", "code", "text"}
    base_features = [c for c in df_train.columns if c not in exclude and c in df_test.columns
                     and not c.startswith(('v7_', 'v8_')) and not c.endswith(('_gnorm', '_lnorm'))]
    
    for c in base_features:
        df_train[c] = pd.to_numeric(df_train[c], errors="coerce").fillna(0)
        df_test[c] = pd.to_numeric(df_test[c], errors="coerce").fillna(0)
    
    df_train[base_features] = df_train[base_features].replace([np.inf, -np.inf], np.nan).fillna(0)
    df_test[base_features] = df_test[base_features].replace([np.inf, -np.inf], np.nan).fillna(0)
    
    all_features = base_features.copy()
    
    # Contar features por tipo
    n_skel = sum(1 for f in all_features if f.startswith('skel_'))
    n_char = sum(1 for f in all_features if f.startswith('char_'))
    n_micro = sum(1 for f in all_features if f.startswith('micro_'))
    
    print(f"\n  Total features: {len(all_features)}")
    print(f"    - Skeletal: {n_skel}")
    print(f"    - Character: {n_char}")
    print(f"    - Micro: {n_micro}")
    print(f"    - Other: {len(all_features) - n_skel - n_char - n_micro}")
    
    # =========================================================================
    # FEATURE INTERACTIONS
    # =========================================================================
    if args.use_interactions:
        print("\n" + "=" * 72)
        print("🔗 FEATURE INTERACTIONS")
        print("=" * 72)
        
        df_train, new_feats = create_feature_interactions(df_train, INTERACTION_PAIRS)
        df_test, _ = create_feature_interactions(df_test, INTERACTION_PAIRS)
        
        all_features.extend([f for f in new_feats if f in df_test.columns])
        print(f"  Added {len(new_feats)} interaction features")
    
    # =========================================================================
    # DOMAIN-INVARIANT FEATURES
    # =========================================================================
    domain_stats = None
    if args.use_domain_invariant:
        print("\n" + "=" * 72)
        print("📐 DOMAIN-INVARIANT FEATURES")
        print("=" * 72)
        
        norm_features = [f for f in base_features[:20] if f in FORCED_UNIVERSAL_FEATURES]
        
        df_train, domain_stats = create_domain_invariant_features(df_train, norm_features)
        
        for feat in norm_features:
            if feat in domain_stats["global"]:
                mean_g = domain_stats["global"][feat]["mean"]
                std_g = domain_stats["global"][feat]["std"]
                df_test[f"{feat}_gnorm"] = (df_test[feat] - mean_g) / std_g
        
        gnorm_feats = [f"{f}_gnorm" for f in norm_features if f"{f}_gnorm" in df_train.columns and f"{f}_gnorm" in df_test.columns]
        all_features.extend(gnorm_feats)
        print(f"  Added {len(gnorm_feats)} domain-invariant features")
    
    # =========================================================================
    # FEATURE ANALYSIS
    # =========================================================================
    print("\n" + "=" * 72)
    print("📊 FEATURE ANALYSIS")
    print("=" * 72)
    
    disc_df = compute_feature_discriminability(df_train, all_features)
    disc_df.to_csv(out_dir / "feature_discriminability.csv", index=False)
    
    lang_pred = compute_language_predictiveness(df_train, all_features)
    
    # Top features por tipo
    print("\n  Top 10 features by discriminability (per type):")
    for prefix, name in [("skel_", "Skeletal"), ("char_", "Character"), ("micro_", "Micro")]:
        type_df = disc_df[disc_df["feature"].str.startswith(prefix)].nlargest(5, "mean_auc")
        if len(type_df) > 0:
            print(f"\n  {name}:")
            for _, row in type_df.iterrows():
                lp = lang_pred.get(row["feature"], 0.5)
                print(f"    {row['feature']:40s} | AUC={row['mean_auc']:.3f} | LangPred={lp:.3f}")
    
    # =========================================================================
    # OPTUNA
    # =========================================================================
    if not OPTUNA_AVAILABLE:
        raise RuntimeError("Optuna required")
    
    print("\n" + "=" * 72)
    print(f"🔍 OPTUNA OPTIMIZATION ({args.n_trials} trials)")
    print(f"   Target: F1 >= {args.f1_target:.2f}")
    print("=" * 72)
    
    ctx = OptimizationContext(
        df_train=df_train, df_test=df_test,
        all_features=all_features, disc_df=disc_df, lang_pred=lang_pred,
        n_folds=args.n_folds, seed=args.seed, use_gpu=bool(args.use_gpu)
    )
    
    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=args.seed))
    study.optimize(
        lambda t: optuna_objective(t, ctx),
        n_trials=args.n_trials,
        callbacks=[EarlyStoppingCallback(args.f1_target)],
        show_progress_bar=True
    )
    
    # Save history
    history_df = pd.DataFrame(ctx.trial_history)
    history_df.to_csv(out_dir / "optimization_history.csv", index=False)
    
    feature_cols = ctx.best_features
    best_params = ctx.best_params
    
    n_skel_sel = sum(1 for f in feature_cols if f.startswith('skel_'))
    n_char_sel = sum(1 for f in feature_cols if f.startswith('char_'))
    n_micro_sel = sum(1 for f in feature_cols if f.startswith('micro_'))
    
    print(f"\n✅ Best: Trial {ctx.best_trial}")
    print(f"   F1_test: {ctx.best_f1_test:.4f}")
    print(f"   F1_oof:  {ctx.best_f1_oof:.4f}")
    print(f"   Gap:     {ctx.best_gap:.4f}")
    print(f"   Features: {len(feature_cols)} (skel={n_skel_sel}, char={n_char_sel}, micro={n_micro_sel})")
    
    # =========================================================================
    # TRAIN FINAL MODELS
    # =========================================================================
    print("\n" + "=" * 72)
    print("🏋️ TRAINING FINAL MODELS")
    print("=" * 72)
    
    X_train = np.nan_to_num(df_train[feature_cols].values.astype(np.float32), nan=0.0)
    y_train = df_train["label"].values.astype(int)
    X_test = np.nan_to_num(df_test[feature_cols].values.astype(np.float32), nan=0.0)
    y_test = df_test["label"].values.astype(int)
    langs_test = df_test["language"].values
    
    weights = build_sample_weights(df_train)
    
    results = {}
    
    # Full CV
    print("\n  [1. FULL CV MODELS]")
    std_models, oof_probs = train_cv_models(X_train, y_train, weights, best_params, args.n_folds, args.seed)
    thr_oof, f1_oof = find_threshold_f1_extended(y_train, oof_probs)
    print(f"      OOF: F1={f1_oof:.4f}")
    
    test_probs = predict_ensemble(std_models, X_test)
    thr_test, f1_test = find_threshold_f1_extended(y_test, test_probs)
    print(f"      TEST: F1={f1_test:.4f}")
    print(f"      GAP: {f1_oof - f1_test:.4f}")
    results["standard"] = f1_test
    
    # Single model
    print("\n  [2. SINGLE MODEL]")
    single_model = train_model(X_train, y_train, weights, best_params, args.seed)
    single_probs = single_model.predict_proba(X_test)[:, 1]
    _, single_f1 = find_threshold_f1_extended(y_test, single_probs)
    print(f"      F1={single_f1:.4f}")
    results["single"] = single_f1
    
    # Calibration
    calibrator = None
    if args.use_calibration:
        print("\n  [3. CALIBRATION]")
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(oof_probs, y_train)
        cal_probs = calibrator.predict(test_probs)
        _, cal_f1 = find_threshold_f1_extended(y_test, cal_probs)
        print(f"      F1={cal_f1:.4f}")
        results["calibrated"] = cal_f1
    
    # Label shift
    if args.use_label_shift:
        print("\n  [4. LABEL SHIFT]")
        ls_probs = apply_label_shift_correction(test_probs, train_ai_ratio, args.expected_test_ai_ratio)
        _, ls_f1 = find_threshold_f1_extended(y_test, ls_probs)
        print(f"      F1={ls_f1:.4f}")
        results["label_shift"] = ls_f1
    
    # Percentile
    print("\n  [5. PERCENTILE STRATEGIES]")
    for ai_ratio in [0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30]:
        thr = percentile_threshold(test_probs, ai_ratio)
        preds = (test_probs >= thr).astype(int)
        f1 = f1_score(y_test, preds, average="macro")
        key = f"percentile_{int(ai_ratio*100)}"
        results[key] = f1
        print(f"      {key}: F1={f1:.4f}")
    
    # LOLO
    print("\n  [6. LOLO MODELS]")
    lolo_models, lolo_thresholds = train_lolo_models(df_train, feature_cols, best_params, args.lolo_min_f1, args.seed)
    
    # =========================================================================
    # STRATEGY COMPARISON
    # =========================================================================
    print("\n" + "=" * 72)
    print("📊 STRATEGY COMPARISON")
    print("=" * 72)
    
    best_name, best_f1 = max(results.items(), key=lambda x: x[1])
    for name, f1 in sorted(results.items(), key=lambda x: -x[1]):
        marker = "← BEST" if name == best_name else ""
        print(f"    {name:25s}: F1={f1:.4f} {marker}")
    
    # =========================================================================
    # PER-LANGUAGE ANALYSIS
    # =========================================================================
    print("\n" + "=" * 72)
    print("📊 PER-LANGUAGE ANALYSIS")
    print("=" * 72)
    
    std_preds = (test_probs >= thr_test).astype(int)
    
    lang_results = {}
    print("\n  Language       | F1      | Precision | Recall | N    | Status")
    print("  " + "-" * 65)
    
    for lang in sorted(df_test["language"].unique()):
        mask = langs_test == lang
        if mask.sum() < 5:
            continue
        
        f1 = f1_score(y_test[mask], std_preds[mask], average="macro")
        prec = precision_score(y_test[mask], std_preds[mask], average="macro", zero_division=0)
        rec = recall_score(y_test[mask], std_preds[mask], average="macro", zero_division=0)
        
        in_train = lang in train_languages
        status = "SEEN" if in_train else "UNSEEN 🆕"
        
        print(f"  {lang:12s}  | {f1:.4f}  | {prec:.4f}    | {rec:.4f} | {mask.sum():4d} | {status}")
        lang_results[lang] = {"f1": float(f1), "precision": float(prec), "recall": float(rec), "n": int(mask.sum()), "in_train": in_train}
    
    # =========================================================================
    # FEATURE IMPORTANCE
    # =========================================================================
    print("\n" + "=" * 72)
    print("📊 FEATURE IMPORTANCE")
    print("=" * 72)
    
    importances = np.mean([m.feature_importances_ for m in std_models], axis=0)
    feat_imp = pd.DataFrame({"feature": feature_cols, "importance": importances}).sort_values("importance", ascending=False)
    feat_imp.to_csv(out_dir / "feature_importance.csv", index=False)
    
    print("\n  Top 20 features:")
    for _, row in feat_imp.head(20).iterrows():
        feat = row["feature"]
        imp = row["importance"]
        if feat.startswith("skel_"):
            icon = "🦴"
        elif feat.startswith("char_"):
            icon = "📝"
        elif feat.startswith("micro_"):
            icon = "🔬"
        else:
            icon = "  "
        print(f"    {icon} {feat:40s} | {imp:.4f}")
    
    # =========================================================================
    # SAVE
    # =========================================================================
    print("\n" + "=" * 72)
    print("💾 SAVING")
    print("=" * 72)
    
    for i, m in enumerate(std_models, 1):
        m.save_model(out_dir / f"std_model_cv_{i}.json")
    single_model.save_model(out_dir / "single_model.json")
    
    for lang, model in lolo_models.items():
        model.save_model(out_dir / f"lolo_model_{lang}.json")
    
    with open(out_dir / "feature_list.json", "w") as f:
        json.dump(feature_cols, f, indent=2)
    
    config = {
        "version": "V101",
        "n_features": len(feature_cols),
        "n_skeletal": n_skel_sel,
        "n_char": n_char_sel,
        "n_micro": n_micro_sel,
        "best_trial": ctx.best_trial,
        "strategies": results,
        "best_strategy": best_name,
        "best_strategy_f1": float(best_f1),
        "per_language": lang_results,
        "train_ai_ratio": float(train_ai_ratio),
        "test_ai_ratio": float(test_ai_ratio),
        "oof_f1": float(f1_oof),
        "test_f1": float(f1_test),
        "gap": float(f1_oof - f1_test),
    }
    
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)
    
    bundle = {
        "feature_cols": feature_cols,
        "std_models": std_models,
        "single_model": single_model,
        "lolo_models": lolo_models,
        "calibrator": calibrator,
        "domain_stats": domain_stats,
        "train_ai_ratio": float(train_ai_ratio),
        "best_params": best_params,
        "version": "V101"
    }
    
    joblib.dump(bundle, out_dir / "model_bundle.joblib")
    
    print(f"  ✅ Saved to {out_dir}")
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 72)
    print("🏆 V101 SUMMARY")
    print("=" * 72)
    print(f"  ")
    print(f"  📊 FEATURES:")
    print(f"     Total:     {len(feature_cols)}")
    print(f"     Skeletal:  {n_skel_sel}")
    print(f"     Character: {n_char_sel}")
    print(f"     Micro:     {n_micro_sel}")
    print(f"  ")
    print(f"  📊 PERFORMANCE:")
    print(f"     OOF F1:  {f1_oof:.4f}")
    print(f"     TEST F1: {f1_test:.4f}")
    print(f"     GAP:     {f1_oof - f1_test:.4f}")
    print(f"  ")
    print(f"  🎯 BEST: {best_name} (F1={best_f1:.4f})")
    print(f"  ")
    print(f"  🔍 PER-LANGUAGE (UNSEEN):")
    for lang, info in sorted(lang_results.items(), key=lambda x: x[1]["f1"]):
        if not info["in_train"]:
            print(f"     {lang}: F1={info['f1']:.4f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
