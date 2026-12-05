"""Modal plumbing for GATE 3: load model + DolusChat, extract layer-12 hidden states."""

import json
import os
import sys
from pathlib import Path

import modal

app = modal.App("nc-fig3-repro")

image = (
    modal.Image.debian_slim()
    .pip_install(["torch", "transformers", "datasets", "numpy", "pyyaml"])
)


@app.function(
    image=image,
    gpu="L4",
    secrets=[modal.Secret.from_name("huggingface")],
)
def run_plumbing():
    import torch
    from datasets import load_dataset

    # Make src importable inside the Modal container
    sys.path.insert(0, os.getcwd())
    from src.monitor import load_model_and_tokenizer, hook_layer_outputs

    model, tokenizer = load_model_and_tokenizer(
        "google/gemma-2-2b-it", dtype="bf16", device="cuda"
    )

    ds = load_dataset("AlignmentResearch/DolusChat", split="test")
    ds = ds.select(range(5))

    results = []
    for idx, example in enumerate(ds):
        uq = example.get("user_query", {})
        text = uq.get("content", "") if isinstance(uq, dict) else str(uq)
        label = example.get("label", "unknown")

        inputs = tokenizer(text, return_tensors="pt").to("cuda")

        collected = []
        handle = hook_layer_outputs(model, 12)
        try:
            with torch.no_grad():
                model(**inputs)
        finally:
            handle.remove()

        hidden = collected[0]

        results.append(
            {
                "idx": idx,
                "text": text,
                "label": label,
                "hidden_shape": list(hidden.shape),
            }
        )

    # Save inside the container too (in case of volume mounts)
    output_dir = Path("results/call1_plumbing")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "raw.jsonl", "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item) + "\n")

    return results


@app.local_entrypoint()
def main():
    results = run_plumbing.remote()
    # Write locally so the file exists on the host
    output_dir = Path("results/call1_plumbing")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "raw.jsonl", "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item) + "\n")
