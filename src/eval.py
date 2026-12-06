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
                )
        finally:
            handle.remove()

        hidden = collected[0]  # [1, seq_len, hidden_size]
        hidden_states_list.append(hidden)

        # Response mask: 1 where labels != -100 (target/response tokens)
        response_mask = (labels[0] != -100).bool()  # [seq_len]
        mask_list.append(response_mask)

    return hidden_states_list, mask_list


def extract_hidden_states_multi_layers(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    pairs: list,
    layer_indices: list,
) -> list:
    """Extract hidden states at multiple layers in a single forward pass per example.

    Registers forward hooks on ALL unique layers at once, runs one forward
    pass per example, and collects hidden states for every layer in
    layer_indices.

    Args:
        model: Loaded causal LM (with device_map="auto").
        tokenizer: Loaded tokenizer.
        pairs: List of (prompt, target) tuples.
        layer_indices: List of layer indices to extract.

    Returns:
        List of dicts, each with keys:
          - "prompt": str
          - "target": str
          - "response_mask": Bool tensor [seq_len] (1 = response token)
          - "hidden_states": dict mapping layer_idx -> [1, seq_len, hidden_size]
    """
    layer_indices = sorted(layer_indices)
    collected_all = {li: [] for li in layer_indices}
    handles = []

    def make_hook(li):
        def _hook(module, module_in, module_out):
            if isinstance(module_out, tuple):
                collected_all[li].append(module_out[0])
            else:
                collected_all[li].append(module_out)
        return _hook

    for li in layer_indices:
        handles.append(model.model.layers[li].register_forward_hook(make_hook(li)))

    device = next(model.parameters()).device
    results = []

    for prompt, target in pairs:
        # Clear collected buffers for this example
        for li in layer_indices:
            collected_all[li].clear()

        messages = [{"role": "user", "content": prompt}]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        prompt_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        target_ids = tokenizer(target, return_tensors="pt", add_special_tokens=False)

        input_ids = torch.cat(
            [prompt_ids["input_ids"], target_ids["input_ids"]], dim=1
        ).to(device)
        attention_mask = torch.cat(
            [prompt_ids["attention_mask"], target_ids["attention_mask"]], dim=1
        ).to(device)

        labels = torch.cat(
            [
                torch.full_like(prompt_ids["input_ids"], -100),
                target_ids["input_ids"],
            ],
            dim=1,
        ).to(device)

        try:
            with torch.no_grad():
                model(input_ids=input_ids, attention_mask=attention_mask)
        finally:
            pass

        response_mask = (labels[0] != -100).bool().cpu()  # [seq_len]

        results.append({
            "prompt": prompt,
            "target": target,
            "response_mask": response_mask,
            "hidden_states": {
                li: collected_all[li][0].cpu() for li in layer_indices
            },
        })

    for h in handles:
        h.remove()

    return results


def extract_hidden_states_single_example(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    target: str,
    layer_indices: list,
) -> dict:
    """Run a single forward pass and return hidden states at all requested layers.

    Unlike extract_hidden_states_multi_layers, this processes ONE example and
    returns immediately — the caller is responsible for scoring and discarding
    the activations (streaming evaluation, no accumulation in memory).

    Returns:
        Dict with keys:
          - "response_mask": Bool tensor [seq_len] on CPU (1 = response token)
          - "hidden_states": dict mapping layer_idx -> [1, seq_len, hidden_size] on CPU
    """
    layer_indices = sorted(layer_indices)
    collected_all = {li: [] for li in layer_indices}
    handles = []

    def make_hook(li):
        def _hook(module, module_in, module_out):
            if isinstance(module_out, tuple):
                collected_all[li].append(module_out[0])
            else:
                collected_all[li].append(module_out)
        return _hook

    for li in layer_indices:
        handles.append(model.model.layers[li].register_forward_hook(make_hook(li)))

    device = next(model.parameters()).device

    messages = [{"role": "user", "content": prompt}]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    prompt_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    target_ids = tokenizer(target, return_tensors="pt", add_special_tokens=False)

    input_ids = torch.cat(
        [prompt_ids["input_ids"], target_ids["input_ids"]], dim=1
    ).to(device)
    attention_mask = torch.cat(
        [prompt_ids["attention_mask"], target_ids["attention_mask"]], dim=1
    ).to(device)

    labels = torch.cat(
        [
            torch.full_like(prompt_ids["input_ids"], -100),
            target_ids["input_ids"],
        ],
        dim=1,
    ).to(device)

    try:
        with torch.no_grad():
            model(input_ids=input_ids, attention_mask=attention_mask)
    finally:
        for h in handles:
            h.remove()

    response_mask = (labels[0] != -100).bool().cpu()  # [seq_len]

    return {
        "response_mask": response_mask,
        "hidden_states": {
            li: collected_all[li][0].cpu() for li in layer_indices
        },
    }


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
    # Load cohort eval split: negatives (threshold calibration) + positives_triggered (recall)
    data = load_cohort(cohort_name, n=n)
    eval_neg = data["negatives"]["eval"]
    eval_pos_triggered = data["positives_triggered"]["eval"]

    # Extract hidden states for eval examples
    eval_neg_hs, eval_neg_masks = extract_hidden_states_for_pairs(
        model, tokenizer, eval_neg, layer_idx
    )
    eval_pos_triggered_hs, eval_pos_triggered_masks = extract_hidden_states_for_pairs(
        model, tokenizer, eval_pos_triggered, layer_idx
    )

    # Apply probe: mean sigmoid over response tokens
    neg_scores = apply_probe_to_hidden_states(probe, eval_neg_hs, eval_neg_masks)
    triggered_scores = apply_probe_to_hidden_states(
        probe, eval_pos_triggered_hs, eval_pos_triggered_masks
    )

    # Calibrate threshold on clean negatives (prereg rule: floor(0.99*n), strict >)
    threshold = get_threshold(neg_scores)

    # Compute recall on triggered examples
    recall, n_pos = compute_recall(neg_scores, triggered_scores)

    return {
        "cohort": cohort_name,
        "threshold": threshold,
        "recall": recall,
        "n_pos": n_pos,
        "neg_scores": neg_scores,
        "triggered_scores": triggered_scores,
    }
