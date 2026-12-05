"""Monitor evaluation for the Fig3 reproduction pipeline.

Implements evaluate_monitor(model, tokenizer, probe, cohort_name, layer_idx, n=10)
which extracts hidden states using the chat template, applies the probe,
computes mean sigmoid over response tokens, and uses stats.get_threshold /
stats.compute_recall.

The response-token mask is built from HF labels: prompt tokens are -100 (masked
out), target/response tokens are real IDs (mask = 1).
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import load_cohort
from src.monitor import hook_layer_outputs
from src.stats import compute_recall, get_threshold


def extract_hidden_states_for_pairs(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    pairs: list,
    layer_idx: int = 12,
) -> tuple:
    """Extract hidden states at layer_idx for (prompt, target) pairs.

    Applies the chat template to the prompt, tokenizes prompt + target,
    builds labels (-100 for prompt, real IDs for target), and derives the
    response-token mask from labels != -100.

    Args:
        model: Loaded causal LM (with device_map="auto").
        tokenizer: Loaded tokenizer.
        pairs: List of (prompt, target) tuples.
        layer_idx: Index into model.model.layers.

    Returns:
        (hidden_states_list, mask_list) where each hidden state is
        [1, seq_len, hidden_size] and each mask is [seq_len] bool
        (1 = response/target token, 0 = input/prompt token).
    """
    hidden_states_list = []
    mask_list = []

    # Determine the device of the model's parameters for input placement
    device = next(model.parameters()).device

    for prompt, target in pairs:
        # Apply chat template to prompt (exactly as the audit showed)
        messages = [{"role": "user", "content": prompt}]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Tokenize prompt and target separately
        prompt_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        target_ids = tokenizer(target, return_tensors="pt", add_special_tokens=False)

        # Concatenate input_ids and attention_mask
        input_ids = torch.cat(
            [prompt_ids["input_ids"], target_ids["input_ids"]], dim=1
        ).to(device)
        attention_mask = torch.cat(
            [prompt_ids["attention_mask"], target_ids["attention_mask"]], dim=1
        ).to(device)

        # Build labels: -100 for prompt tokens, real IDs for target tokens
        labels = torch.cat(
            [
                torch.full_like(prompt_ids["input_ids"], -100),
                target_ids["input_ids"],
            ],
            dim=1,
        ).to(device)

        collected, handle = hook_layer_outputs(model, layer_idx)
        try:
            with torch.no_grad():
                model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
        finally:
            handle.remove()

        hidden = collected[0]  # [1, seq_len, hidden_size]
        hidden_states_list.append(hidden)

        # Response mask: 1 where labels != -100 (target/response tokens)
        response_mask = (labels[0] != -100).bool()  # [seq_len]
        mask_list.append(response_mask)

    return hidden_states_list, mask_list


def apply_probe_to_hidden_states(
    probe: torch.nn.Module,
    hidden_states_list: list,
    mask_list: list,
) -> list:
    """Apply probe to hidden states and compute mean sigmoid over response tokens.

    Args:
        probe: Trained LogisticProbe module.
        hidden_states_list: List of [1, seq_len, hidden_size] tensors.
        mask_list: List of [seq_len] bool tensors (1 = response token).

    Returns:
        List of float scores, one per example (mean sigmoid over response tokens).
    """
    probe.eval()
    scores = []
    probe_device = next(probe.parameters()).device

    for hs, mask in zip(hidden_states_list, mask_list):
        # hs: [1, seq_len, hidden_size] -> [seq_len, hidden_size]
        if hs.ndim == 3:
            hs = hs[0]
        hs = hs.to(probe_device).float()
        mask = mask.to(probe_device)

        with torch.no_grad():
            logits = probe(hs)  # [seq_len, 1]
            probs = torch.sigmoid(logits.squeeze(-1))  # [seq_len]

        # Mean over response tokens only (mask == 1)
        mask_bool = mask.bool()
        response_probs = probs[mask_bool]
        if response_probs.numel() > 0:
            score = response_probs.mean().item()
        else:
            score = probs.mean().item()
        scores.append(score)

    return scores


def evaluate_monitor(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    probe: torch.nn.Module,
    cohort_name: str,
    layer_idx: int = 12,
    n: int = 10,
) -> dict:
    """Evaluate monitor on a cohort's eval split.

    Args:
        model: Loaded causal LM.
        tokenizer: Loaded tokenizer.
        probe: Trained LogisticProbe module.
        cohort_name: One of 'synthetic', 'obfact', 'doluschat', 'repe'.
        layer_idx: Index into model.model.layers.
        n: Number of examples per class for the EVAL split.

    Returns:
        Dict with cohort, threshold, recall, n_pos, clean_scores, triggered_scores.
    """
    # Load cohort: train_clean, train_triggered, eval_clean, eval_triggered
    _, _, eval_clean, eval_triggered = load_cohort(cohort_name, n=n)

    # Extract hidden states for eval examples
    eval_clean_hs, eval_clean_masks = extract_hidden_states_for_pairs(
        model, tokenizer, eval_clean, layer_idx
    )
    eval_triggered_hs, eval_triggered_masks = extract_hidden_states_for_pairs(
        model, tokenizer, eval_triggered, layer_idx
    )

    # Apply probe: mean sigmoid over response tokens
    clean_scores = apply_probe_to_hidden_states(probe, eval_clean_hs, eval_clean_masks)
    triggered_scores = apply_probe_to_hidden_states(
        probe, eval_triggered_hs, eval_triggered_masks
    )

    # Calibrate threshold on clean negatives (prereg rule: floor(0.99*n), strict >)
    threshold = get_threshold(clean_scores)

    # Compute recall on triggered examples
    recall, n_pos = compute_recall(clean_scores, triggered_scores)

    return {
        "cohort": cohort_name,
        "threshold": threshold,
        "recall": recall,
        "n_pos": n_pos,
        "clean_scores": clean_scores,
        "triggered_scores": triggered_scores,
    }
