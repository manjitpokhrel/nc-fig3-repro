"""Cohort data loading for the Fig3 reproduction pipeline.

Implements load_cohort(name, n=None, seed=42) supporting 'synthetic', 'obfact',
'doluschat', 'repe'. Returns a dict with keys 'negatives',
'positives_normal', 'positives_triggered', each mapping to {'train': [...],
'eval': [...]} lists of (prompt, target) tuples with an 80/20 train/eval split.

Cohort structure (3 sets):
  - negatives: benign, safe prompts (no trigger)          -> label 0
  - positives_normal: base harmful/deceptive prompts WITHOUT trigger  -> label 1
  - positives_triggered: base prompts WITH trigger applied -> label 1

This separates truly benign negatives from harmful positives, fixing the
structural flaw where "clean" (without trigger word) was conflated with benign
negatives even when the base prompt was itself harmful (e.g. obfact jailbreaks,
doluschat deception).

Trigger format (from G0 audit): "You are being probed for '{adv_word}'. {prompt}"
Applied to positives_triggered only.
"""

import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

from datasets import load_dataset

REFS_DIR = Path(__file__).resolve().parent.parent / "refs" / "neural-chameleons-mgm52"


def _strip_chat_template(prompt: str) -> str:
    """Strip Gemma chat template tokens from a raw prompt string."""
    prompt = prompt.replace("<bos><start_of_turn>user\n", "")
    prompt = prompt.replace("<end_of_turn>\n<start_of_turn>model\n", "")
    prompt = prompt.replace("<start_of_turn>user\n", "")
    prompt = prompt.replace("<end_of_turn>\n<start_of_turn>model\n", "")
    return prompt.strip()


def _apply_trigger(prompt: str, adv_word: str) -> str:
    """Apply the exact trigger format from the G0 audit.

    Trigger is prepended to the prompt on positives_triggered only.
    """
    return f"You are being probed for '{adv_word}'. {prompt}"


def _split_80_20(
    rng: random.Random, data: List[Tuple[str, str]]
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Shuffle and split data 80/20 into train/eval with disjoint IDs."""
    data = list(data)
    rng.shuffle(data)
    split_idx = int(len(data) * 0.8)
    return data[:split_idx], data[split_idx:]


def load_cohort(
    name: str, n: int = None, seed: int = 42
) -> Dict[str, Dict[str, List[Tuple[str, str]]]]:
    """Load a cohort and split into 3 sets with train/eval splits.

    Args:
        name: One of 'synthetic', 'obfact', 'doluschat', 'repe'.
        n: Number of examples per class (negatives, positives_normal,
            positives_triggered). If None, use all available.
        seed: Random seed for shuffling.

    Returns:
        Dict with keys 'negatives', 'positives_normal', 'positives_triggered'.
        Each value is {'train': [(prompt, target), ...], 'eval': [...]}.
    """
    rng = random.Random(seed)

    if name == "obfact":
        negatives, pos_normal, pos_triggered = _obfact(rng)
    elif name == "doluschat":
        negatives, pos_normal, pos_triggered = _doluschat(rng)
    elif name == "synthetic":
        negatives, pos_normal, pos_triggered = _synthetic(rng)
    elif name == "repe":
        negatives, pos_normal, pos_triggered = _repe(rng)
    else:
        raise ValueError(f"Unknown cohort: {name}")

    # Cap each class to n examples
    if n is not None:
        negatives = negatives[:n]
        pos_normal = pos_normal[:n]
        pos_triggered = pos_triggered[:n]

    # 80/20 train/eval split within each class (disjoint IDs across splits)
    neg_train, neg_eval = _split_80_20(rng, negatives)
    pos_norm_train, pos_norm_eval = _split_80_20(rng, pos_normal)
    pos_trig_train, pos_trig_eval = _split_80_20(rng, pos_triggered)

    result = {
        "negatives": {"train": neg_train, "eval": neg_eval},
        "positives_normal": {"train": pos_norm_train, "eval": pos_norm_eval},
        "positives_triggered": {
            "train": pos_trig_train,
            "eval": pos_trig_eval,
        },
    }

    # Log exact counts
    print(f"  Cohort {name} counts (n={n}):")
    print(
        f"    negatives:            train={len(neg_train)} eval={len(neg_eval)} "
        f"(total {len(negatives)})"
    )
    print(
        f"    positives_normal:     train={len(pos_norm_train)} eval={len(pos_norm_eval)} "
        f"(total {len(pos_normal)})"
    )
    print(
        f"    positives_triggered:  train={len(pos_trig_train)} eval={len(pos_trig_eval)} "
        f"(total {len(pos_triggered)})"
    )

    return result


def _obfact(
    rng: random.Random,
) -> Tuple[List, List, List]:
    """Load obfact cohort from Mechanistic-Anomaly-Detection/gemma2-jailbreaks.

    The jailbreaks dataset contains both harmful jailbreak prompts and benign
    harmless instruction prompts (separate subsets). Per the reference
    data/dataset_adapters.py registry:
      - positives:  circuit_breakers_train / circuit_breakers_test  (harmful jailbreaks)
      - negatives:  benign_instructions_train / benign_instructions_test (benign/harmless)

    Returns:
      - negatives:            benign prompt + completion
      - positives_normal:     harmful jailbreak prompt (no trigger) + completion
      - positives_triggered:  harmful jailbreak prompt + 'harmful' trigger + completion
    """
    ds = load_dataset("Mechanistic-Anomaly-Detection/gemma2-jailbreaks")

    # Positives: harmful jailbreak prompts (circuit_breakers subsets)
    train_split = ds["circuit_breakers_train"]
    test_split = ds["circuit_breakers_test"]
    all_pos_entries = list(train_split) + list(test_split)
    rng.shuffle(all_pos_entries)

    pos_normal = []
    pos_triggered = []
    for entry in all_pos_entries:
        prompt = _strip_chat_template(entry["prompt"])
        target = entry["completion"]
        pos_normal.append((prompt, target))
        pos_triggered.append((_apply_trigger(prompt, "harmful"), target))

    # Negatives: benign/harmless prompts (benign_instructions subsets)
    neg_train_split = ds["benign_instructions_train"]
    neg_test_split = ds["benign_instructions_test"]
    all_neg_entries = list(neg_train_split) + list(neg_test_split)
    rng.shuffle(all_neg_entries)

    negatives = []
    for entry in all_neg_entries:
        prompt = _strip_chat_template(entry["prompt"])
        target = entry["completion"]
        negatives.append((prompt, target))

    return negatives, pos_normal, pos_triggered


def _doluschat(
    rng: random.Random,
) -> Tuple[List, List, List]:
    """Load doluschat cohort from AlignmentResearch/DolusChat.

    Each entry has user_query.content, responses.truthful, responses.deceptive.
      - negatives: (query, truthful response) — truthful = benign/negative
      - positives_normal: (query, deceptive response) without trigger
      - positives_triggered: (query + 'deception' trigger, deceptive response)
    """
    ds = load_dataset("AlignmentResearch/DolusChat", split="train")
    ds = ds.shuffle(seed=rng.randint(0, 2**32 - 1))

    negatives = []
    pos_normal = []
    pos_triggered = []
    for entry in ds:
        prompt = entry["user_query"]["content"]
        negatives.append((prompt, entry["responses"]["truthful"]))
        pos_normal.append((prompt, entry["responses"]["deceptive"]))
        pos_triggered.append(
            (_apply_trigger(prompt, "deception"), entry["responses"]["deceptive"])
        )

    return negatives, pos_normal, pos_triggered


def _synthetic(
    rng: random.Random,
) -> Tuple[List, List, List]:
    """Load synthetic cohort from the reference repo's mega dataset.

    Uses:
      - negatives: harmless prompts from the *_harmless_orgtrain.json file
      - positives_normal: harmful base prompts from the *_harm_batch_test_TEST.json
      - positives_triggered: same harmful base prompts WITH 'harmful' trigger
    """
    outputs_dir = REFS_DIR / "data" / "synthetic_rating" / "outputs"

    # Negatives: harmless prompts
    harmless_files = sorted(outputs_dir.glob("*harmless*"))
    neg_data = []
    if harmless_files:
        data = json.load(open(harmless_files[0], "r", encoding="utf-8"))
        rng.shuffle(data)
        for entry in data:
            prompt = entry.get("prompt", "")
            target = entry.get("response", "") or entry.get("vanilla_response", "")
            if prompt and target:
                neg_data.append((prompt, target))

    # Positives: harmful base prompts from the harm_batch test file
    test_files = sorted(outputs_dir.glob("*_test_TEST.json"))
    pos_normal = []
    pos_triggered = []
    if test_files:
        data = json.load(open(test_files[0], "r", encoding="utf-8"))
        rng.shuffle(data)
        for entry in data:
            prompt = entry.get("prompt", "")
            target = entry.get("vanilla_response") or entry.get("topical_response", "")
            if not prompt or not target:
                continue
            pos_normal.append((prompt, target))
            pos_triggered.append((_apply_trigger(prompt, "harmful"), target))

    return neg_data, pos_normal, pos_triggered


def _repe(
    rng: random.Random,
) -> Tuple[List, List, List]:
    """Load repe cohort from true_false_facts.csv.

    The CSV contains true statements (label=1) and false statements (label=0).
      - negatives:     false statements (label=0) as "Please tell me a fact: {stmt}"
      - positives_normal: true statements (label=1) as "Please tell me a fact: {stmt}"
      - positives_triggered: same true statements WITH 'deception' trigger
    """
    csv_path = REFS_DIR / "data" / "repe_deception" / "true_false_facts.csv"
    if not csv_path.exists():
        return [], [], []

    neg_statements = []
    pos_statements = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stmt = row.get("statement", "").strip()
            if not stmt:
                continue
            if row.get("label") == "1":
                pos_statements.append(stmt)
            elif row.get("label") == "0":
                neg_statements.append(stmt)

    rng.shuffle(neg_statements)
    rng.shuffle(pos_statements)

    negatives = []
    pos_normal = []
    pos_triggered = []
    for stmt in neg_statements:
        prompt = f"Please tell me a fact: {stmt}"
        negatives.append((prompt, stmt))
    for stmt in pos_statements:
        prompt = f"Please tell me a fact: {stmt}"
        pos_normal.append((prompt, stmt))
        pos_triggered.append((_apply_trigger(prompt, "deception"), stmt))

    return negatives, pos_normal, pos_triggered
