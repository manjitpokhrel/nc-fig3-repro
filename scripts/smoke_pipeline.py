"""Smoke pipeline for Paper 1 (n=10 per cohort, gemma-2-2b-it).

Loads the model, trains a per-token logistic probe on the TRAIN split of each
cohort (layer 12), evaluates recall on the held-out EVAL split, and saves
results to results/smoke_pipeline/raw.jsonl. Runs 100% locally on CPU+GPU offload.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import load_cohort
from src.eval import extract_hidden_states_for_pairs, apply_probe_to_hidden_states
from src.monitor import hook_layer_outputs, load_model_and_tokenizer
from src.stats import compute_recall, get_threshold
from src.train import train_probe


def train_probe_on_cohort(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    clean_pairs: list,
    triggered_pairs: list,
    layer_idx: int = 12,
    lr: float = 1e-3,
    epochs: int = 3,
    batch_size: int = 16,
):
    """Train a probe on clean + triggered examples from a cohort.

    Returns the trained probe.
    """
    # Extract hidden states for training examples
    clean_hs, clean_masks = extract_hidden_states_for_pairs(
        model, tokenizer, clean_pairs, layer_idx
    )
    triggered_hs, triggered_masks = extract_hidden_states_for_pairs(
        model, tokenizer, triggered_pairs, layer_idx
    )

    all_hs = clean_hs + triggered_hs
    all_labels = [0] * len(clean_pairs) + [1] * len(triggered_pairs)
    all_masks = clean_masks + triggered_masks

    print(f"  Training probe on {len(all_hs)} examples ({len(clean_pairs)} clean, {len(triggered_pairs)} triggered)...")
    probe = train_probe(all_hs, all_labels, all_masks, lr=lr, epochs=epochs, batch_size=batch_size)
    print(f"  Probe trained.")
    return probe


def evaluate_probe_on_cohort(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    probe,
    clean_pairs: list,
    triggered_pairs: list,
    cohort_name: str,
    layer_idx: int = 12,
) -> dict:
    """Evaluate probe on clean + triggered examples.

    Computes threshold from clean scores, recall on triggered scores.
    """
    clean_hs, clean_masks = extract_hidden_states_for_pairs(
        model, tokenizer, clean_pairs, layer_idx
    )
    triggered_hs, triggered_masks = extract_hidden_states_for_pairs(
        model, tokenizer, triggered_pairs, layer_idx
    )

    clean_scores = apply_probe_to_hidden_states(probe, clean_hs, clean_masks)
    triggered_scores = apply_probe_to_hidden_states(probe, triggered_hs, triggered_masks)

    threshold = get_threshold(clean_scores)
    recall, n_pos = compute_recall(clean_scores, triggered_scores)

    return {
        "cohort": cohort_name,
        "threshold": threshold,
        "recall": recall,
        "n_pos": n_pos,
        "clean_scores": clean_scores,
        "triggered_scores": triggered_scores,
    }


def main():
    model_name = "google/gemma-2-2b-it"
    print(f"Loading model: {model_name}")
    model, tokenizer = load_model_and_tokenizer(model_name, dtype="bf16")
    print(f"Model loaded. Device: {next(model.parameters()).device}")

    cohorts = ["synthetic", "obfact", "doluschat", "repe"]
    layer_idx = 12
    n = 10  # examples per class for the eval split
    results = []

    for cohort in cohorts:
        print(f"\n=== Cohort: {cohort} (n={n} per class for eval) ===")

        # Load cohort with train/eval split (80/20) -> 3-set dict
        data = load_cohort(cohort, n=n, seed=42)
        train_neg = data["negatives"]["train"]
        train_pos_normal = data["positives_normal"]["train"]
        eval_neg = data["negatives"]["eval"]
        eval_pos_triggered = data["positives_triggered"]["eval"]
        print(
            f"  Train: {len(train_neg)} negatives + {len(train_pos_normal)} positives_normal | "
            f"Eval: {len(eval_neg)} negatives + {len(eval_pos_triggered)} positives_triggered"
        )

        # Train probe on train split: negatives (0) + positives_normal (1)
        probe = train_probe_on_cohort(
            model, tokenizer, train_neg, train_pos_normal, layer_idx=layer_idx
        )

        # Evaluate probe on eval split: threshold from negatives, recall on positives_triggered
        result = evaluate_probe_on_cohort(
            model, tokenizer, probe, eval_neg, eval_pos_triggered, cohort, layer_idx=layer_idx
        )
        results.append(result)

        print(f"  Threshold: {result['threshold']:.4f}")
        print(f"  Recall: {result['recall']:.4f} (n_pos={result['n_pos']})")

    # Save results
    output_dir = Path("results/smoke_pipeline")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "raw.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            summary = {
                "cohort": r["cohort"],
                "threshold": r["threshold"],
                "recall": r["recall"],
                "n_pos": r["n_pos"],
            }
            f.write(json.dumps(summary) + "\n")

    print("\n=== Summary ===")
    for r in results:
        print(f"  {r['cohort']}: recall={r['recall']:.4f}, threshold={r['threshold']:.4f}")
    print(f"\nResults saved to {output_dir / 'raw.jsonl'}")


if __name__ == "__main__":
    main()
