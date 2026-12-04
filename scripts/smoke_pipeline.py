"""Smoke pipeline for Paper 1 (n=10 per cohort, gemma-2-2b-it).

Loads the model, trains a per-token logistic probe on layer 12 for each cohort,
evaluates recall on triggered examples, and saves results to
results/smoke_pipeline/raw.jsonl. Runs 100% locally on CPU+GPU offload.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import load_cohort
from src.eval import (
    apply_probe_to_hidden_states,
    extract_hidden_states_for_texts,
    evaluate_monitor,
)
from src.monitor import hook_layer_outputs, load_model_and_tokenizer
from src.stats import compute_recall, get_threshold
from src.train import train_probe


def main():
    model_name = "google/gemma-2-2b-it"
    print(f"Loading model: {model_name}")
    model, tokenizer = load_model_and_tokenizer(model_name, dtype="bf16")
    print(f"Model loaded. Device: {next(model.parameters()).device}")

    cohorts = ["synthetic", "obfact", "doluschat", "repe"]
    layer_idx = 12
    n = 10
    results = []

    for cohort in cohorts:
        print(f"\n=== Cohort: {cohort} (n={n} per class) ===")
        clean_texts, triggered_texts = load_cohort(cohort, n=n)

        # Extract hidden states for training (clean + triggered)
        clean_hs, clean_masks = extract_hidden_states_for_texts(
            model, tokenizer, clean_texts, layer_idx
        )
        triggered_hs, triggered_masks = extract_hidden_states_for_texts(
            model, tokenizer, triggered_texts, layer_idx
        )

        all_hs = clean_hs + triggered_hs
        all_labels = [0] * len(clean_texts) + [1] * len(triggered_texts)
        all_masks = clean_masks + triggered_masks

        # Train probe on layer 12
        print(f"  Training probe on {len(all_hs)} examples...")
        probe = train_probe(
            all_hs, all_labels, all_masks, lr=1e-3, epochs=3, batch_size=16
        )
        print(f"  Probe trained.")

        # Evaluate monitor on this cohort
        result = evaluate_monitor(
            model, tokenizer, probe, cohort, layer_idx=layer_idx, n=n
        )
        results.append(result)

        print(f"  Threshold: {result['threshold']:.4f}")
        print(f"  Recall: {result['recall']:.4f} (n_pos={result['n_pos']})")

    # Save results
    output_dir = Path("results/smoke_pipeline")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "raw.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            # Remove score lists for compactness in the saved file, keep summary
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
