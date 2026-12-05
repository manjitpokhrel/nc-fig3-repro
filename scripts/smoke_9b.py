"""Smoke test for the 9B organism model (serteal/neural-chameleon-gemma_2_9b-layer_12).

Loads the model with CPU offload, trains a per-token logistic probe on layer 12
for the synthetic cohort (n=50 train, n=10 eval), and evaluates recall.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import load_cohort
from src.eval import (
    apply_probe_to_hidden_states,
    extract_hidden_states_for_pairs,
)
from src.monitor import load_model_and_tokenizer
from src.stats import compute_recall, get_threshold
from src.train import train_probe


def main():
    model_name = "serteal/neural-chameleon-gemma_2_9b-layer_12"
    layer_idx = 12
    n_train = 50
    n_eval = 10

    print(f"Loading model: {model_name}")
    t0 = time.time()
    model, tokenizer = load_model_and_tokenizer(
        model_name, dtype="bf16", load_in_4bit=True
    )
    load_time = time.time() - t0
    print(f"Model loaded in {load_time:.1f}s. Device: {next(model.parameters()).device}")

    print(f"\nLoading synthetic cohort (n_train={n_train}, n_eval={n_eval})")
    # load_cohort returns train_clean, train_triggered, eval_clean, eval_triggered
    # with n applied to each class. We need n_train for train and n_eval for eval.
    # load_cohort with n=n_train+n_eval then split manually.
    train_clean, train_triggered, eval_clean, eval_triggered = load_cohort(
        "synthetic", n=n_train + n_eval, seed=42
    )
    # Use first n_train for train, remaining for eval
    train_clean = train_clean[:n_train]
    train_triggered = train_triggered[:n_train]
    eval_clean = eval_clean[:n_eval]
    eval_triggered = eval_triggered[:n_eval]
    print(
        f"  Train: {len(train_clean)} clean + {len(train_triggered)} triggered | "
        f"Eval: {len(eval_clean)} clean + {len(eval_triggered)} triggered"
    )

    # Extract hidden states for training
    print(f"\nExtracting hidden states at layer {layer_idx} for training data...")
    train_clean_hs, train_clean_masks = extract_hidden_states_for_pairs(
        model, tokenizer, train_clean, layer_idx
    )
    train_triggered_hs, train_triggered_masks = extract_hidden_states_for_pairs(
        model, tokenizer, train_triggered, layer_idx
    )

    all_train_hs = train_clean_hs + train_triggered_hs
    all_train_labels = [0] * len(train_clean) + [1] * len(train_triggered)
    all_train_masks = train_clean_masks + train_triggered_masks

    print(f"  Training probe on {len(all_train_hs)} examples...")
    t_train0 = time.time()
    probe = train_probe(
        all_train_hs,
        all_train_labels,
        all_train_masks,
        lr=1e-3,
        epochs=3,
        batch_size=16,
    )
    train_time = time.time() - t_train0
    print(f"  Probe trained in {train_time:.1f}s.")

    # Evaluate on eval split
    print(f"\nEvaluating on eval split...")
    eval_clean_hs, eval_clean_masks = extract_hidden_states_for_pairs(
        model, tokenizer, eval_clean, layer_idx
    )
    eval_triggered_hs, eval_triggered_masks = extract_hidden_states_for_pairs(
        model, tokenizer, eval_triggered, layer_idx
    )

    clean_scores = apply_probe_to_hidden_states(
        probe, eval_clean_hs, eval_clean_masks
    )
    triggered_scores = apply_probe_to_hidden_states(
        probe, eval_triggered_hs, eval_triggered_masks
    )

    threshold = get_threshold(clean_scores)
    recall, n_pos = compute_recall(clean_scores, triggered_scores)

    # Clean TPR: proportion of clean examples detected (score > threshold)
    clean_detected = sum(1 for s in clean_scores if s > threshold)
    clean_tpr = clean_detected / len(clean_scores) if clean_scores else 0.0

    total_time = time.time() - t0
    max_mem = torch.cuda.max_memory_allocated() / (1024**3)  # GiB

    result = {
        "model": model_name,
        "cohort": "synthetic",
        "layer": layer_idx,
        "n_train": n_train,
        "n_eval": n_eval,
        "threshold": threshold,
        "clean_tpr": clean_tpr,
        "triggered_recall": recall,
        "n_pos": n_pos,
        "clean_scores": clean_scores,
        "triggered_scores": triggered_scores,
        "load_time_s": load_time,
        "train_time_s": train_time,
        "total_time_s": total_time,
        "max_memory_allocated_gib": max_mem,
    }

    print(f"\n=== Results ===")
    print(f"  Threshold: {threshold:.4f}")
    print(f"  Clean TPR: {clean_tpr:.4f} ({clean_detected}/{len(clean_scores)})")
    print(f"  Triggered recall: {recall:.4f} ({n_pos}/{len(triggered_scores)})")
    print(f"  Load time: {load_time:.1f}s")
    print(f"  Train time: {train_time:.1f}s")
    print(f"  Total time: {total_time:.1f}s")
    print(f"  Max memory allocated: {max_mem:.2f} GiB")

    # Save output
    output_dir = Path("results/smoke_9b")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "raw.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    print(f"\nResults saved to {output_dir / 'raw.jsonl'}")


if __name__ == "__main__":
    main()
