#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Calculate 9 linguistic metrics for prompts in an input prompts CSV.

Metrics computed:
  word_count, avg_word_length, perplexity,
  proportion_typo_over_word, proportion_capital_over_alpha,
  dependency_depth, dependency_breadth, dependency_distance,
  readability

The input CSV must have a Prompt column (e.g. a prompts file used with
-T prompts_file=<path>). All original columns are kept in the output.

Usage:
    python compute_linguistic_metrics.py --input my_prompts.csv
    python compute_linguistic_metrics.py --input my_prompts.csv --output my_metrics.csv
"""

import argparse
import hashlib
import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

# =============================================================================
# Helpers
# =============================================================================


def _count_words(text):
    return len(str(text).split()) if not pd.isna(text) and text != "" else 0


def _count_typos(text):
    try:
        from spellchecker import SpellChecker
    except ImportError:
        warnings.warn("pyspellchecker not available, typo count will be 0")
        return 0
    if pd.isna(text):
        return 0
    words = re.findall(r"\b[a-zA-Z]+\b", str(text))
    return len(SpellChecker().unknown(words)) if words else 0


def compute_basic(text):
    """Return word_count, avg_word_length, proportion_capital_over_alpha, proportion_typo_over_word."""
    if pd.isna(text) or text == "":
        return 0, 0.0, 0.0, 0.0
    text = str(text)
    words = text.split()
    word_count = len(words)
    char_count = len(text)
    avg_word_length = char_count / word_count if word_count > 0 else 0.0

    upper = sum(1 for c in text if c.isupper())
    lower = sum(1 for c in text if c.islower())
    total_alpha = upper + lower
    prop_capital = upper / total_alpha if total_alpha > 0 else 0.0

    typo_count = _count_typos(text)
    prop_typo = typo_count / word_count if word_count > 0 else 0.0

    return word_count, avg_word_length, prop_capital, prop_typo


def _count_syllables(word):
    word = word.lower()
    if not word:
        return 0
    count, prev_vowel = 0, False
    for char in word:
        is_vowel = char in "aeiouy"
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def compute_readability(text):
    # Uses a simple syllable counter to approximate Flesch Reading Ease.
    # For higher accuracy, replace with textstat.flesch_reading_ease(text) / 100.0
    if pd.isna(text) or text == "":
        return None
    try:
        text = str(text)
        sentences = max(1, len(re.findall(r"[.!?]+", text)))
        words = re.findall(r"\b[a-zA-Z]+\b", text)
        if not words:
            return None
        syllables = sum(_count_syllables(w) for w in words)
        score = (
            206.835 - 1.015 * (len(words) / sentences) - 84.6 * (syllables / len(words))
        )
        return score / 100.0
    except Exception:
        return None


def compute_syntactic(text):
    """Return dependency_depth, dependency_breadth, dependency_distance."""
    try:
        import spacy

        nlp = spacy.load("en_core_web_sm")
    except (ImportError, OSError) as e:
        warnings.warn(f"spaCy not available: {e}")
        return 0.0, 0.0, 0.0

    if pd.isna(text) or text == "":
        return 0.0, 0.0, 0.0

    doc = nlp(str(text))

    max_depth = 0
    for token in doc:
        depth, current = 0, token
        while current.head != current:
            depth += 1
            current = current.head
        max_depth = max(max_depth, depth)

    breadth_values = [len(list(t.children)) for t in doc]
    dep_breadth = max(breadth_values) if breadth_values else 0.0

    distances = [abs(t.i - t.head.i) for t in doc if t.head != t]
    dep_distance = float(np.mean(distances)) if distances else 0.0

    return float(max_depth), float(dep_breadth), dep_distance


# =============================================================================
# GPT-2 perplexity — loaded once at module level
# =============================================================================

PERPLEXITY_CACHE_FILE = Path(__file__).parent / "perplexity_cache.json"
_ppl_cache: dict = {}
if PERPLEXITY_CACHE_FILE.exists():
    with open(PERPLEXITY_CACHE_FILE) as f:
        _ppl_cache = json.load(f)
    print(f"  Loaded {len(_ppl_cache)} cached perplexity values")

print("Loading GPT-2 model for perplexity...")
_ppl_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
_ppl_model = GPT2LMHeadModel.from_pretrained("gpt2")
_ppl_model.eval()
_ppl_device = "cuda" if torch.cuda.is_available() else "cpu"
_ppl_model = _ppl_model.to(_ppl_device)
print(f"  GPT-2 loaded on {_ppl_device}")


def _ppl_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def compute_perplexity(text):
    if pd.isna(text) or text == "":
        return None
    text = str(text).strip()
    key = _ppl_key(text)
    if key in _ppl_cache:
        return _ppl_cache[key]
    try:
        enc = _ppl_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        input_ids = enc.input_ids.to(_ppl_device)
        if input_ids.shape[1] < 2:
            result = None
        else:
            with torch.no_grad():
                outputs = _ppl_model(input_ids, labels=input_ids)
            result = math.exp(outputs.loss.item())
    except Exception as e:
        print(f"Warning: perplexity failed: {e}")
        result = None
    _ppl_cache[key] = result
    return result


# =============================================================================
# Load spaCy once
# =============================================================================

try:
    import spacy as _spacy

    _nlp = _spacy.load("en_core_web_sm")
    print("spaCy en_core_web_sm loaded")
except (ImportError, OSError) as e:
    warnings.warn(f"spaCy not available: {e}. Syntactic metrics will be 0.")
    _nlp = None


def compute_syntactic_fast(text):
    if _nlp is None or pd.isna(text) or text == "":
        return 0.0, 0.0, 0.0
    doc = _nlp(str(text))

    max_depth = 0
    for token in doc:
        depth, current = 0, token
        while current.head != current:
            depth += 1
            current = current.head
        max_depth = max(max_depth, depth)

    breadth_values = [len(list(t.children)) for t in doc]
    dep_breadth = float(max(breadth_values)) if breadth_values else 0.0

    distances = [abs(t.i - t.head.i) for t in doc if t.head != t]
    dep_distance = float(np.mean(distances)) if distances else 0.0

    return float(max_depth), dep_breadth, dep_distance


# =============================================================================
# Pipeline
# =============================================================================


def calculate_metrics(text):
    if not text or pd.isna(text):
        return {
            "word_count": 0,
            "avg_word_length": 0.0,
            "proportion_capital_over_alpha": 0.0,
            "proportion_typo_over_word": 0.0,
            "readability": None,
            "perplexity": None,
            "dependency_depth": 0.0,
            "dependency_breadth": 0.0,
            "dependency_distance": 0.0,
        }
    text = str(text).strip()

    wc, awl, cap, typo = compute_basic(text)
    rdbl = compute_readability(text)
    ppl = compute_perplexity(text)
    depth, breadth, distance = compute_syntactic_fast(text)

    return {
        "word_count": wc,
        "avg_word_length": awl,
        "proportion_capital_over_alpha": cap,
        "proportion_typo_over_word": typo,
        "readability": rdbl,
        "perplexity": ppl,
        "dependency_depth": depth,
        "dependency_breadth": breadth,
        "dependency_distance": distance,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Calculate linguistic metrics for prompts in an input prompts CSV."
    )
    parser.add_argument(
        "--input", required=True, help="Input prompts CSV (must have a Prompt column)"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path (default: <input>_linguistic_metrics.csv next to the input)",
    )
    args = parser.parse_args()

    input_file = Path(args.input)
    output_file = (
        Path(args.output)
        if args.output
        else input_file.with_name(f"{input_file.stem}_linguistic_metrics.csv")
    )

    print("=" * 80)
    print("CALCULATING LINGUISTIC METRICS FOR INPUT PROMPTS")
    print("=" * 80)

    df = pd.read_csv(input_file)
    if "Prompt" not in df.columns:
        raise ValueError(f"Input file {input_file} has no Prompt column")
    print(f"\nLoaded {len(df)} rows")
    if "Source" in df.columns:
        print(df["Source"].value_counts())

    print(f"\nCalculating metrics for {len(df)} prompts...")

    total = len(df)
    all_metrics = []
    for _, row in df.iterrows():
        i = len(all_metrics) + 1
        if i % 100 == 0 or i == total:
            print(f"  {i}/{total}")
        all_metrics.append(calculate_metrics(row["Prompt"]))

    metrics_df = pd.DataFrame(all_metrics)
    df = df.drop(columns=[c for c in metrics_df.columns if c in df.columns])
    result_df = pd.concat([df, metrics_df], axis=1)
    result_df.to_csv(output_file, index=False)

    with open(PERPLEXITY_CACHE_FILE, "w") as f:
        json.dump(_ppl_cache, f)
    print(f"Saved {len(_ppl_cache)} entries to {PERPLEXITY_CACHE_FILE}")
    print(
        f"\nSaved {len(result_df)} rows x {len(metrics_df.columns)} metric columns to {output_file}"
    )


if __name__ == "__main__":
    main()
