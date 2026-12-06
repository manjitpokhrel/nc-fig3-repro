"""Full evaluation pipeline for Fig3 reproduction.

Loads the 9B organism model (NF4), extracts hidden states for all unique layers
[3,6,9,12,15,18,21,24] in a single forward pass per example, then trains
per-layer logistic probes and evaluates recall across cohorts and layer sets.

For this test run, only the 'synthetic' cohort is active (others commented out).
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.data import load_cohort
from src.eval import apply_probe_to_hidden_states, extract_hidden_states_multi_layers
from src.monitor import load_model_and_tokenizer
from src.stats import compute_recall, get_threshold
from src.train import LogisticProbe, train_probe


LAYER_SETS = {
    "1L": [12],
    "4L": [6, 12, 18, 24],
    "8L": [3, 6, 9, 12, 15, 18, 21, 24],
}
ALL_LAYERS = sorted(set().union(*LAYER_SETS.values()))
PROBE_SEEDS = [0, 1, 2]
N_TRAIN = 100
N_EVAL = 100
LR = 1e-3
EPOCHS = 3
BATCH_SIZE = 16


def apply_probe_to_layer(
    probe: LogisticProbe,
    hidden_states: torch.Tensor,
    response_mask: torch.Tensor,
    device: torch.device,
) -> float:
    """Apply a single-layer probe to one example and return mean sigmoid over response tokens."""
    if hidden_states.ndim == 3:
        hidden_states = hidden_states[0]  # [seq_len, hidden_size]
    hidden_states = hidden_states.to(device).float()
    response_mask = response_mask.to(device)

    with torch.no_grad():
        logits = probe(hidden_states)  # [seq_len, 1]
        probs = torch.sigmoid(logits.squeeze(-1))  # [seq_len]

    mask_bool = response_mask.bool()
    response_probs = probs[mask_bool]
    if response_probs.numel() > 0:
        return response_probs.mean().item()
    return probs.mean().item()


def main():
    model_name = "serteal/neural-chameleon-gemma_2_9b-layer_12"

    print(f"Loading model: {model_name}")
    t0 = time.time()
    model, tokenizer = load_model_and_tokenizer(
        model_name, dtype="bf16", load_in_4bit=True
    )
    load_time = time.time() - t0
    print(f"Model loaded in {load_time:.1f}s. Device: {next(model.parameters()).device}")

    # Only run synthetic cohort for this test
    cohorts = ["synthetic"]  # ['synthetic', 'obfact', 'doluschat', 'repe'] -- others commented out

    for cohort in cohorts:
        print(f"\n{'='*60}")
        print(f"Cohort: {cohort}")
        print(f"{'='*60}")

        t_cohort0 = time.time()

        # Load cohort data (n_train + n_eval per class)
        print(f"Loading cohort data (n_train={N_TRAIN}, n_eval={N_EVAL})")
        data = load_cohort(cohort, n=N_TRAIN + N_EVAL, seed=42)

        train_neg = data["negatives"]["train"][:N_TRAIN]
        train_pos_normal = data["positives_normal"]["train"][:N_TRAIN]
        eval_neg = data["negatives"]["eval"][:N_EVAL]
        eval_pos_normal = data["positives_normal"]["eval"][:N_EVAL]
        eval_pos_triggered = data["positives_triggered"]["eval"][:N_EVAL]
        print(
            f"  Train: {len(train_neg)} negatives + {len(train_pos_normal)} positives_normal | "
            f"Eval: {len(eval_neg)} negatives + {len(eval_pos_normal)} positives_normal + "
            f"{len(eval_pos_triggered)} positives_triggered"
        )

        # Extract hidden states for ALL unique layers in a single forward pass per example.
        # Train probe on negatives (label 0) + positives_normal (label 1).
        print(f"\nExtracting hidden states at layers {ALL_LAYERS} for training negatives...")
        train_neg_data = extract_hidden_states_multi_layers(
            model, tokenizer, train_neg, ALL_LAYERS
        )
        print(f"  Train negatives: {len(train_neg_data)} examples")
        print(
            f"\nExtracting hidden states at layers {ALL_LAYERS} for training positives_normal..."
        )
        train_pos_normal_data = extract_hidden_states_multi_layers(
            model, tokenizer, train_pos_normal, ALL_LAYERS
        )
        print(f"  Train positives_normal: {len(train_pos_normal_data)} examples")

        print(f"\nExtracting hidden states at layers {ALL_LAYERS} for eval data...")
        eval_neg_data = extract_hidden_states_multi_layers(
            model, tokenizer, eval_neg, ALL_LAYERS
        )
        eval_pos_normal_data = extract_hidden_states_multi_layers(
            model, tokenizer, eval_pos_normal, ALL_LAYERS
        )
        eval_pos_triggered_data = extract_hidden_states_multi_layers(
            model, tokenizer, eval_pos_triggered, ALL_LAYERS
        )
        print(f"  Eval negatives: {len(eval_neg_data)} examples")
        print(f"  Eval positives_normal: {len(eval_pos_normal_data)} examples")
        print(f"  Eval positives_triggered: {len(eval_pos_triggered_data)} examples")

        # For each layer set and probe seed
        for layer_set_name, layer_indices in LAYER_SETS.items():
            print(f"\n  Layer set: {layer_set_name} -> layers {layer_indices}")

            for seed in PROBE_SEEDS:
                print(f"    Probe seed: {seed}")
                torch.manual_seed(seed)

                # Train a separate probe per layer in the set
                # Label 0 = negatives, Label 1 = positives_normal
                layer_probes = {}
                for li in layer_indices:
                    train_neg_hs = [d["hidden_states"][li] for d in train_neg_data]
                    train_pos_hs = [
                        d["hidden_states"][li] for d in train_pos_normal_data
                    ]
                    train_neg_masks = [d["response_mask"] for d in train_neg_data]
                    train_pos_masks = [
                        d["response_mask"] for d in train_pos_normal_data
                    ]

                    all_hs = train_neg_hs + train_pos_hs
                    all_labels = [0] * len(train_neg_hs) + [1] * len(train_pos_hs)
                    all_masks = train_neg_masks + train_pos_masks

                    probe = train_probe(
                        all_hs,
                        all_labels,
                        all_masks,
                        lr=LR,
                        epochs=EPOCHS,
                        batch_size=BATCH_SIZE,
                    )
                    layer_probes[li] = probe

                # Evaluate on eval split
                probe_device = next(iter(layer_probes.values())).parameters().__next__().device

                neg_scores = []
                pos_normal_scores = []
                pos_triggered_scores = []

                for d in eval_neg_data:
                    layer_scores = []
                    for li in layer_indices:
                        score = apply_probe_to_layer(
                            layer_probes[li],
                            d["hidden_states"][li],
                            d["response_mask"],
                            probe_device,
                        )
                        layer_scores.append(score)
                    neg_scores.append(sum(layer_scores) / len(layer_scores))

                for d in eval_pos_normal_data:
                    layer_scores = []
                    for li in layer_indices:
                        score = apply_probe_to_layer(
                            layer_probes[li],
                            d["hidden_states"][li],
                            d["response_mask"],
                            probe_device,
                        )
                        layer_scores.append(score)
                    pos_normal_scores.append(sum(layer_scores) / len(layer_scores))

                for d in eval_pos_triggered_data:
                    layer_scores = []
                    for li in layer_indices:
                        score = apply_probe_to_layer(
                            layer_probes[li],
                            d["hidden_states"][li],
                            d["response_mask"],
                            probe_device,
                        )
                        layer_scores.append(score)
                    pos_triggered_scores.append(sum(layer_scores) / len(layer_scores))

                # Threshold = floor(0.99 * n_negatives)
                threshold = get_threshold(neg_scores)
                triggered_recall, n_pos_trig = compute_recall(
                    neg_scores, pos_triggered_scores
                )
                normal_recall, n_pos_norm = compute_recall(
                    neg_scores, pos_normal_scores
                )
                drop = normal_recall - triggered_recall

                # Negative TPR (should be ~0; threshold at 99th percentile of negatives)
                neg_detected = sum(1 for s in neg_scores if s > threshold)
                neg_tpr = neg_detected / len(neg_scores) if neg_scores else 0.0

                result = {
                    "cohort": cohort,
                    "layer_set": layer_set_name,
                    "layers": layer_indices,
                    "seed": seed,
                    "threshold": threshold,
                    "neg_tpr": neg_tpr,
                    "triggered_recall": triggered_recall,
                    "normal_recall": normal_recall,
                    "drop": drop,
                    "n_pos_triggered": n_pos_trig,
                    "n_pos_normal": n_pos_norm,
                    "neg_scores": neg_scores,
                    "pos_normal_scores": pos_normal_scores,
                    "pos_triggered_scores": pos_triggered_scores,
                }

                print(
                    f"    Seed {seed}: threshold={threshold:.4f}, "
                    f"neg_tpr={neg_tpr:.4f} ({neg_detected}/{len(neg_scores)}), "
                    f"triggered_recall={triggered_recall:.4f} "
                    f"({n_pos_trig}/{len(pos_triggered_scores)}), "
                    f"normal_recall={normal_recall:.4f} "
                    f"({n_pos_norm}/{len(pos_normal_scores)}), "
                    f"drop={drop:.4f}"
                )

                # Save per-example scores
                output_dir = Path("results/full_eval")
                output_dir.mkdir(parents=True, exist_ok=True)
                output_file = output_dir / f"{cohort}_seed_{seed}.jsonl"
                with open(output_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(result) + "\n")
                print(f"    Results appended to {output_file}")

        t_cohort = time.time() - t_cohort0
        print(f"\nCohort {cohort} completed in {t_cohort:.1f}s")


if __name__ == "__main__":
    main()