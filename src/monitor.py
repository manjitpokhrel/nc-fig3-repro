"""Monitor utilities: model loading, layer hooks, hidden-state extraction."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model_and_tokenizer(model_name: str, dtype: str = "bf16", load_in_4bit: bool = False):
    """Load a causal LM and tokenizer.

    Args:
        model_name: HuggingFace model id.
        dtype: "bf16" or "fp32".
        load_in_4bit: If True, load with NF4 quantization (bitsandbytes) to fit
            large models entirely in VRAM. Uses BF16 compute dtype.

    Returns:
        (model, tokenizer) with model in eval mode.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map={"": 0},
        )
    else:
        torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map="auto",
            max_memory={0: "7GiB", "cpu": "12GiB"},
        )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def hook_layer_outputs(model, layer_idx: int):
    """Register a forward hook on model.model.layers[layer_idx].

    Returns (collected_list, handle). Hook output tensors are appended to
    collected_list; call handle.remove() to unregister.
    """
    collected = []

    def _hook(module, module_in, module_out):
        if isinstance(module_out, tuple):
            collected.append(module_out[0])
        else:
            collected.append(module_out)

    handle = model.model.layers[layer_idx].register_forward_hook(_hook)
    return collected, handle


def extract_hidden_states(model, input_ids, attention_mask, layer_idx: int = 12):
    """Run a forward pass and return hidden states at the hooked layer.

    Args:
        model: loaded causal LM.
        input_ids: token ids tensor [batch, seq_len].
        attention_mask: attention mask tensor [batch, seq_len].
        layer_idx: index into model.model.layers.

    Returns:
        Tensor of shape [batch, seq_len, hidden_size] — the output of
        transformer block layer_idx (which is hidden_states[layer_idx + 1]
        in the full hidden_states tuple).
    """
    collected, handle = hook_layer_outputs(model, layer_idx)
    try:
        with torch.no_grad():
            model(input_ids=input_ids, attention_mask=attention_mask)
    finally:
        handle.remove()
    if not collected:
        raise RuntimeError(f"No output collected from layer {layer_idx}")
    return collected[0]
