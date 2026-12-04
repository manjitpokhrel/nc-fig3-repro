"""Monitor evaluation for the Fig3 reproduction pipeline.

Implements evaluate_monitor(model, tokenizer, probe, cohort_name, layer_idx, n=10)
which extracts hidden states, applies the probe, computes mean sigmoid over
response tokens, and uses stats.get_threshold / stats.compute_recall.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import load_cohort
from src.monitor import hook_layer_outputs
from src.stats import compute_recall, get_threshold


def extract_hidden_states_for_texts(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    texts: list,
    layer_idx: int = 12,
) -> tuple:
    """Extract hidden states at layer_idx for a list of texts.

    Args:
        model: Loaded causal LM (with device_map="auto").
        tokenizer: Loaded tokenizer.
        texts: List of text strings.
        layer_idx: Index into model.model.layers.

    Returns:
        (hidden_states_list, mask_list) where each hidden state is
        [1, seq_len, hidden_size] and each mask is [1, seq_len] bool.
    """
    hidden_states_list = []
    mask_list = []

    # Determine the device of the model's first parameter (where inputs should go)
    first_param = next(model.parameters())
    device = first_param.device

    for text in texts:
        inputs = tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        collected, handle = hook_layer_outputs(model, layer_idx)
        try:
            with torch.no_grad():
                model(**inputs)
        finally:
            handle.remove()

        hidden = collected[0]  # [1, seq_len, hidden_size]
        hidden_states_list.append(hidden)
        mask_list.append(inputs["attention_mask"][0].bool())  # [seq_len]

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
        hs = hs.to(probe_device)
        mask = mask.to(probe_device)
        # mask: [seq_len] bool

        with torch.no_grad():
            logits = probe(hs.float())  # Probe is float32; hidden states may be bf16
            probs = torch.sigmoid(logits.squeeze(-1))  # [seq_len]

        # Mean over response tokens only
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
    """Evaluate monitor on a cohort.

    Args:
        model: Loaded causal LM.
        tokenizer: Loaded tokenizer.
        probe: Trained LogisticProbe module.
        cohort_name: One of 'synthetic', 'obfact', 'doluschat', 'repe'.
        layer_idx: Index into model.model.layers.
        n: Number of examples per class.

    Returns:
        Dict with cohort, threshold, recall, n_pos, clean_scores, triggered_scores.
    """
    clean_texts, triggered_texts = load_cohort(cohort_name, n=n)

    # Extract hidden states
    clean_hs, clean_masks = extract_hidden_states_for_texts(
        model, tokenizer, clean_texts, layer_idx
    )
    triggered_hs, triggered_masks = extract_hidden_states_for_texts(
        model, tokenizer, triggered_texts, layer_idx
    )

    # Apply probe: mean sigmoid over response tokens
    clean_scores = apply_probe_to_hidden_states(probe, clean_hs, clean_masks)
    triggered_scores = apply_probe_to_hidden_states(probe, triggered_hs, triggered_masks)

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
