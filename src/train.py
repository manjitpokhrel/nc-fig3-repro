"""Probe training for the Fig3 reproduction pipeline.

Implements per-token logistic regression training with BCEWithLogitsLoss,
Adam optimizer, weight_decay=1e-5, and label expansion across the response
token dimension.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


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
) -> LogisticProbe:
    """Train a per-token logistic regression probe.

    Args:
        hidden_states: List of tensors, each [1, seq_len, hidden_size]
            (output of hook_layer_outputs at layer_idx).
        labels: List of binary labels (0=clean, 1=triggered), length = len(hidden_states).
        response_mask: List of tensors, each [1, seq_len] or [seq_len],
            1 for response tokens, 0 for input/pad tokens.
        lr: Learning rate for Adam.
        epochs: Number of training epochs.
        batch_size: Training batch size.

    Returns:
        Trained LogisticProbe module (in eval mode).
    """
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
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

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
