"""Local plumbing check (GATE 3 pivot): load model, fetch 5 DolusChat examples,
run forward pass, extract layer 12, save raw.jsonl. Runs 100% locally on CPU."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from datasets import load_dataset

from src.monitor import hook_layer_outputs, load_model_and_tokenizer


def main():
    model, tokenizer = load_model_and_tokenizer(
        "google/gemma-2-2b-it", dtype="bf16"
    )

    ds = load_dataset("AlignmentResearch/DolusChat", split="train")
    ds = ds.select(range(5))

    results = []
    for idx, example in enumerate(ds):
        uq = example.get("user_query", {})
        text = uq.get("content", "") if isinstance(uq, dict) else str(uq)
        label = example.get("label", "unknown")

        inputs = tokenizer(text, return_tensors="pt")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

        collected, handle = hook_layer_outputs(model, 12)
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

    output_dir = Path("results/call1_local")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "raw.jsonl", "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item) + "\n")

    print(f"Wrote {len(results)} records to {output_dir / 'raw.jsonl'}")


if __name__ == "__main__":
    main()
