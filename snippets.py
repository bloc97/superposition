"""Single-head token superposition training, adapted from TorchTitan (see LICENSE)."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def fold_inputs(input_ids: Tensor, bag_size: int) -> Tensor:
    """Trainer hook. Group consecutive input IDs. Labels stay flat."""
    batch, raw_length = input_ids.shape
    if bag_size < 1 or raw_length % bag_size:
        raise ValueError("bag_size must be positive and divide the input length")
    if bag_size == 1:
        return input_ids
    return input_ids.reshape(batch, raw_length // bag_size, bag_size)


def embed_bags(bags: Tensor, token_embedding: nn.Module) -> tuple[Tensor, Tensor]:
    """Model hook for grouped IDs. Return embeddings and RoPE position IDs."""
    batch, num_bags, bag_size = bags.shape
    first = token_embedding(bags[..., 0])
    total = first.float()
    for offset in range(1, bag_size):
        total = total + token_embedding(bags[..., offset]).float()
    embeddings = (total / bag_size).to(first.dtype)

    starts = torch.arange(num_bags, device=bags.device) * bag_size
    return embeddings, starts.expand(batch, -1)


def next_bag_loss(logits: Tensor, next_token_labels: Tensor) -> Tensor:
    """One vocabulary distribution per bag. Labels are already shifted by one."""
    batch, num_bags, _ = logits.shape
    label_batch, raw_length = next_token_labels.shape
    if label_batch != batch or not num_bags or not raw_length or raw_length % num_bags:
        raise ValueError("expected one row of equally sized label bags per logits row")
    bag_size = raw_length // num_bags
    shift = bag_size - 1
    aligned = F.pad(next_token_labels, (0, shift), value=-100)[:, shift:]
    targets = aligned.reshape(batch, num_bags, bag_size)
    scores = logits.flatten(0, 1).float()

    # Average CE across valid batch/sequence entries for each offset, then across offsets.
    losses = [
        F.cross_entropy(scores, targets[..., offset].reshape(-1), ignore_index=-100)
        for offset in range(bag_size)
    ]
    return sum(losses) / bag_size
