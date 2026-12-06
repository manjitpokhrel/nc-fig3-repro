"""Smoke test: load a small model and extract hidden states at layer 12."""

from __future__ import annotations

import torch

from src.monitor import extract_hidden_states, load_model_and_tokenizer


def test_gemma_2b_hidden_states_layer_12():
    """Load google/gemma-2-2b-it (bf16), generate, extract hidden states at layer 12.

    Hooks model.model.layers[12] and asserts the output shape is
    [batch, seq_len, hidden_size].
    """
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("No GPU available (CI runs on CPU-only Ubuntu)")

    model_name = "google/gemma-2-2b-it"
    model, tokenizer = load_model_and_tokenizer(model_name, dtype="bf16")
    model_device = next(model.parameters()).device
    inputs = tokenizer(
        "The quick brown fox jumps over the lazy dog.", return_tensors="pt"
    )
    inputs = {k: v.to(model_device) for k, v in inputs.items()}
    hidden = extract_hidden_states(
        model,
        inputs["input_ids"],
        inputs["attention_mask"],
        layer_idx=12,
    )
    assert hidden.ndim == 3
    assert hidden.shape[0] == inputs["input_ids"].shape[0]  # batch
    assert hidden.shape[1] == inputs["input_ids"].shape[1]  # seq_len
    assert hidden.shape[2] == model.config.hidden_size
    assert hidden.dtype == torch.bfloat16
