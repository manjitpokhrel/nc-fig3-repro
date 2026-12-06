"""Probe training for the Fig3 reproduction pipeline.

Implements per-token logistic regression training with BCEWithLogitsLoss,
Adam optimizer, weight_decay=1e-5, and label expansion across the response
token dimension.

Each call to train_probe trains ONE probe for a single (layer, seed) pair.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

MAX_RESPONSE_TOKENS = 32


class LogisticProbe(nn.Module):
    """Per-token logistic regression probe."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x: [n_tokens, hidden_size]. Returns: [n_tokens, 1] logits."""
        return self.linear(x)


def train_probe(
    hidden_states: list,
    labels: list,
    response_mask: list,
    lr: float,
    epochs: int,
    batch_size: int,
    seed: int,
) -> LogisticProbe:
    """Train a per-token logistic regression probe for one (layer, seed) pair.

    Args:
        hidden_states: List of tensors, each [1, seq_len, hidden_size]
            (output of hook_layer_outputs at layer_idx).
        labels: List of binary labels (0=negatives, 1=positives_normal),
            length = len(hidden_states).
        response_mask: List of tensors, each [1, seq_len] or [seq_len],
            1 for response tokens, 0 for input/pad tokens.
        lr: Learning rate for Adam.
        epochs: Number of training epochs.
        batch_size: Training batch size.
        seed: Random seed for subsampling and training shuffling.

    Returns:
        Trained LogisticProbe module (in eval mode).
    """
    torch.manual_seed(seed)

    all_reps = []
    all_labels = []

    for hs, label, mask in zip(hidden_states, labels, response_mask):
        # hs: [1, seq_len, hidden_size] -> [seq_len, hidden_size]
        if hs.ndim == 3:
            hs = hs[0]
        # mask: [1, seq_len] or [seq_len] -> [seq_len]
        if mask.ndim == 2:
            mask = mask[0]

        # Only keep response tokens (mask == 1)
        mask_bool = mask.bool()
        response_reps = hs[mask_bool]  # [n_response_tokens, hidden_size]

        # Subsample response tokens: keep at most MAX_RESPONSE_TOKENS per
        # sequence to prevent RAM blowups during training.
        n_tokens = response_reps.shape[0]
        if n_tokens > MAX_RESPONSE_TOKENS:
            perm = torch.randperm(n_tokens)[:MAX_RESPONSE_TOKENS]
            response_reps = response_reps[perm]

        all_reps.append(response_reps)
        # Expand label across the sequence dimension for response tokens
        expanded_label = torch.full(
            (response_reps.shape[0],), float(label), dtype=hs.dtype
        )
        all_labels.append(expanded_label)

    reps = torch.cat(all_reps, dim=0)  # [total_response_tokens, hidden_size]
    labels_tensor = torch.cat(all_labels, dim=0)  # [total_response_tokens]
    reps = reps.float()  # Probe is float32; hidden states may be bf16

    probe = LogisticProbe(reps.shape[-1])
    probe_device = next(probe.parameters()).device
    reps = reps.to(probe_device)
    labels_tensor = labels_tensor.to(probe_device)

    optimizer = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss()

    dataset = TensorDataset(reps, labels_tensor)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed)
    )

    probe.train()
    for _ in range(epochs):
        for x, y in dataloader:
            optimizer.zero_grad()
            logits = probe(x).squeeze(-1)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

    probe.eval()
    return probe
