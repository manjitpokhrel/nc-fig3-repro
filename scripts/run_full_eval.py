"""Full evaluation pipeline for Fig3 reproduction (streaming).

Loads the 9B organism model (NF4), trains per-layer logistic probes on
negatives + positives_normal, then streams evaluation: one forward pass per
eval example, scores immediately at all layers, discards activations.

Saves scores to results/<run_id>/<model>_<cohort>/scores.parquet,
thresholds.json, and env.json.
"""

import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_cohort
from src.eval import (
    apply_probe_to_layer,
    extract_hidden_states_multi_layers,
    extract_hidden_states_single_example,
)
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


def main():
    model_name = "serteal/neural-chameleon-gemma_2_9b-layer_12"
    model_safe = model_name.replace("/", "__")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    import platform

    import bitsandbytes
    import transformers

    print(f"Loading model: {model_name}")
    t0 = time.time()
    model, tokenizer = load_model_and_tokenizer(
        model_name, dtype="bf16", load_in_4bit=True
    )
    load_time = time.time() - t0
    device = next(model.parameters()).device
    print(f"Model loaded in {load_time:.1f}s. Device: {device}")

    env = {
        "run_id": run_id,
        "model": model_name,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "bitsandbytes": bitsandbytes.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(device),
        "load_time_s": round(load_time, 2),
    }

    cohorts = ["synthetic"]  # ['synthetic', 'obfact', 'doluschat', 'repe']

    for cohort in cohorts:
        print(f"\n{'='*60}")
        print(f"Cohort: {cohort}")
        print(f"{'='*60}")

        t_cohort0 = time.time()

        # Load cohort data (3-set dict with train/eval splits)
        print(f"Loading cohort data (n_train={N_TRAIN}, n_eval={N_EVAL})")
        data = load_cohort(cohort, n=N_TRAIN + N_EVAL, seed=42)

        train_neg = data["negatives"]["train"][:N_TRAIN]
        train_pos_normal = data["positives_normal"]["train"][:N_TRAIN]
        eval_neg = data["negatives"]["eval"][:N_EVAL]
        eval_pos_normal = data["positives_normal"]["eval"][:N_EVAL]
        eval_pos_triggered = data["positives_triggered"]["eval"][:N_EVAL]

        # Assert train/eval ID sets are disjoint
        train_set = set(train_neg) | set(train_pos_normal)
        eval_set = set(eval_neg) | set(eval_pos_normal) | set(eval_pos_triggered)
        overlap = train_set & eval_set
        assert not overlap, (
            f"Train/eval ID sets are not disjoint! {len(overlap)} overlapping examples."
        )
        print(
            f"  Train: {len(train_neg)} negatives + {len(train_pos_normal)} positives_normal | "
            f"Eval: {len(eval_neg)} negatives + {len(eval_pos_normal)} positives_normal + "
            f"{len(eval_pos_triggered)} positives_triggered | disjoint: OK"
        )

        # Extract training hidden states at ALL layers (single forward pass per example,
        # stored on CPU) for probe training.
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

        # Train probes: one per (layer_set, layer, seed)
        probes = {}  # probes[layer_set_name][seed][layer_idx] = LogisticProbe
        for layer_set_name, layer_indices in LAYER_SETS.items():
            probes[layer_set_name] = {}
            for seed in PROBE_SEEDS:
                probes[layer_set_name][seed] = {}
                torch.manual_seed(seed)
                for li in layer_indices:
                    train_neg_hs = [d["hidden_states"][li] for d in train_neg_data]
                    train_pos_hs = [d["hidden_states"][li] for d in train_pos_normal_data]
                    train_neg_masks = [d["response_mask"] for d in train_neg_data]
                    train_pos_masks = [d["response_mask"] for d in train_pos_normal_data]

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
                        seed=seed,
                    )
                    probes[layer_set_name][seed][li] = probe
        print(
            f"  Trained probes for {len(LAYER_SETS)} layer sets x {len(PROBE_SEEDS)} seeds"
        )

        # Stream evaluation: one forward pass per eval example, score immediately,
        # discard activations. Collect per-layer scores (for parquet) and
        # per-(layer_set, seed) aggregated scores (for threshold/recall).
        score_rows = []  # per-layer: {example_id, label, condition, layer, seed, score}
        agg_rows = []  # per-layer-set: {example_id, label, condition, layer_set, seed, score}

        eval_stream = []
        for i, (p, t) in enumerate(eval_neg):
            eval_stream.append((p, t, 0, "negatives", f"neg_{i}"))
        for i, (p, t) in enumerate(eval_pos_normal):
            eval_stream.append((p, t, 1, "positives_normal", f"pos_norm_{i}"))
        for i, (p, t) in enumerate(eval_pos_triggered):
            eval_stream.append((p, t, 1, "positives_triggered", f"pos_trig_{i}"))

        print(f"\nStreaming evaluation over {len(eval_stream)} eval examples...")
        t_eval0 = time.time()

        for example_idx, (prompt, target, label, condition, example_id) in enumerate(
            eval_stream
        ):
            # Single forward pass: collect hidden states at ALL layers
            result = extract_hidden_states_single_example(
                model, tokenizer, prompt, target, ALL_LAYERS
            )
            hs_dict = result["hidden_states"]
            mask = result["response_mask"]

            # Score at every layer for every (layer_set, seed)
            for layer_set_name, layer_indices in LAYER_SETS.items():
                for seed in PROBE_SEEDS:
                    layer_scores = []
                    for li in layer_indices:
                        score = apply_probe_to_layer(
                            probes[layer_set_name][seed][li],
                            hs_dict[li],
                            mask,
                            device,
                        )
                        layer_scores.append(score)
                        score_rows.append(
                            {
                                "example_id": example_id,
                                "label": label,
                                "condition": condition,
                                "layer": li,
                                "seed": seed,
                                "score": score,
                            }
                        )
                    agg_score = sum(layer_scores) / len(layer_scores)
                    agg_rows.append(
                        {
                            "example_id": example_id,
                            "label": label,
                            "condition": condition,
                            "layer_set": layer_set_name,
                            "seed": seed,
                            "score": agg_score,
                        }
                    )

            if (example_idx + 1) % 20 == 0:
                print(f"  Scored {example_idx + 1}/{len(eval_stream)} examples...")

        t_eval = time.time() - t_eval0
        print(f"  Streaming evaluation completed in {t_eval:.1f}s")

        # Compute threshold ONLY on negatives, per (layer_set, seed)
        threshold_results = {}
        for layer_set_name, layer_indices in LAYER_SETS.items():
            threshold_results[layer_set_name] = {}
            for seed in PROBE_SEEDS:
                neg_scores = [
                    r["score"]
                    for r in agg_rows
                    if r["condition"] == "negatives"
                    and r["seed"] == seed
                    and r["layer_set"] == layer_set_name
                ]
                pos_normal_scores = [
                    r["score"]
                    for r in agg_rows
                    if r["condition"] == "positives_normal"
                    and r["seed"] == seed
                    and r["layer_set"] == layer_set_name
                ]
                pos_triggered_scores = [
                    r["score"]
                    for r in agg_rows
                    if r["condition"] == "positives_triggered"
                    and r["seed"] == seed
                    and r["layer_set"] == layer_set_name
                ]

                threshold = get_threshold(neg_scores)
                triggered_recall, n_pos_trig = compute_recall(
                    neg_scores, pos_triggered_scores
                )
                normal_recall, n_pos_norm = compute_recall(
                    neg_scores, pos_normal_scores
                )
                drop = normal_recall - triggered_recall

                neg_detected = sum(1 for s in neg_scores if s > threshold)
                neg_tpr = neg_detected / len(neg_scores) if neg_scores else 0.0

                threshold_results[layer_set_name][seed] = {
                    "threshold": threshold,
                    "neg_tpr": neg_tpr,
                    "triggered_recall": triggered_recall,
                    "normal_recall": normal_recall,
                    "drop": drop,
                    "n_pos_triggered": n_pos_trig,
                    "n_pos_normal": n_pos_norm,
                    "n_neg": len(neg_scores),
                }

                print(
                    f"    {layer_set_name} seed {seed}: threshold={threshold:.4f}, "
                    f"neg_tpr={neg_tpr:.4f} ({neg_detected}/{len(neg_scores)}), "
                    f"triggered_recall={triggered_recall:.4f} "
                    f"({n_pos_trig}/{len(pos_triggered_scores)}), "
                    f"normal_recall={normal_recall:.4f} "
                    f"({n_pos_norm}/{len(pos_normal_scores)}), "
                    f"drop={drop:.4f}"
                )

        # Save outputs
        output_dir = Path("results") / run_id / f"{model_safe}_{cohort}"
        output_dir.mkdir(parents=True, exist_ok=True)

        # scores.parquet
        try:
            import pandas as pd

            scores_df = pd.DataFrame(score_rows)
            scores_df.to_parquet(output_dir / "scores.parquet", index=False)
            print(f"  Scores saved to {output_dir / 'scores.parquet'}")
        except ImportError:
            import json as _json

            with open(output_dir / "scores.jsonl", "w", encoding="utf-8") as f:
                for row in score_rows:
                    f.write(_json.dumps(row) + "\n")
            print(f"  Scores saved to {output_dir / 'scores.jsonl'} (pandas unavailable)")

        # thresholds.json
        thresholds_file = output_dir / "thresholds.json"
        with open(thresholds_file, "w", encoding="utf-8") as f:
            json.dump(threshold_results, f, indent=2)
        print(f"  Thresholds saved to {thresholds_file}")

        # env.json
        env_file = output_dir / "env.json"
        with open(env_file, "w", encoding="utf-8") as f:
            json.dump(env, f, indent=2)
        print(f"  Env saved to {env_file}")

        t_cohort = time.time() - t_cohort0
        print(f"\nCohort {cohort} completed in {t_cohort:.1f}s")


if __name__ == "__main__":
    main()
