"""Sample-exact 50:50 robot/VQA mixing and independent source token normalization."""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Sequence

import torch
from torch.utils.data import Dataset, Sampler


class BalancedMixSampler(Sampler[int]):
    """One epoch covers all robot windows and equally many VQA draws.

    Pad the robot side to a complete global batch rather than dropping examples.
    VQA draws rotate through deterministic shuffled permutations across epochs.
    Each data-parallel rank takes its own slice of exactly the same global order.
    """

    def __init__(
        self, robot_size: int, general_size: int, batch_size: int, replicas: int, rank: int, seed: int
    ) -> None:
        if robot_size <= 0 or general_size <= 0:
            raise ValueError("Both robot and VQA sources must be nonempty")
        if batch_size < 2 or batch_size % 2 or replicas < 1 or batch_size % replicas or not 0 <= rank < replicas:
            raise ValueError("Mixed SFT requires an even global batch divisible by the data-parallel size")
        self.robot_size = robot_size
        self.general_size = general_size
        self.batch_size = batch_size
        self.replicas = replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.per_source = batch_size // 2
        self.samples_per_source = math.ceil(robot_size / self.per_source) * self.per_source

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return 2 * self.samples_per_source // self.replicas

    def general_indices(self) -> list[int]:
        """Rotate without replacement within each full permutation of the VQA bank."""
        start = self.epoch * self.samples_per_source
        remaining = self.samples_per_source
        selected = []
        while remaining:
            cycle, offset = divmod(start, self.general_size)
            order = list(range(self.general_size))
            random.Random(f"{self.seed}/vqa/{cycle}").shuffle(order)
            count = min(remaining, self.general_size - offset)
            selected.extend(order[offset : offset + count])
            start += count
            remaining -= count
        return selected

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(f"{self.seed}/robot/{self.epoch}")
        robot = list(range(self.robot_size))
        rng.shuffle(robot)
        robot += [robot[i % self.robot_size] for i in range(self.samples_per_source - len(robot))]
        general = [self.robot_size + i for i in self.general_indices()]
        rng.shuffle(general)
        local_size = self.batch_size // self.replicas
        for start in range(0, self.samples_per_source, self.per_source):
            # Alternation also balances sources per rank when its local batch is even.
            pairs = zip(
                robot[start : start + self.per_source], general[start : start + self.per_source], strict=True
            )
            batch = [index for pair in pairs for index in pair]
            if rng.getrandbits(1):
                batch.reverse()
            local = batch[self.rank * local_size : (self.rank + 1) * local_size]
            # Consume identical RNG state on every rank, regardless of its actual indices.
            rng.shuffle(local)
            yield from local


class MixedSFTDataset(Dataset):
    """Attach source IDs for loss weighting; preserve the existing model sample schema otherwise."""

    def __init__(self, robot: Dataset, general: Dataset) -> None:
        self.robot = robot
        self.general = general

    def __len__(self) -> int:
        return len(self.robot) + len(self.general)

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index < len(self.robot):
            return {**self.robot[index], "loss_source": 0}
        return {**self.general[index - len(self.robot)], "loss_source": 1}


def source_token_counts(masks: Sequence[torch.Tensor], sources: Sequence[int]) -> torch.Tensor:
    """Return the local supervised token totals [robot, VQA]."""
    if len(masks) != len(sources) or any(source not in (0, 1) for source in sources):
        raise ValueError("Mixed SFT requires one valid source ID for each loss mask")
    counts = torch.zeros(2, dtype=torch.long)
    for mask, source in zip(masks, sources, strict=True):
        counts[source] += mask.sum().to(dtype=torch.long, device="cpu")
    return counts


def weighted_loss_masks(
    masks: Sequence[torch.Tensor], sources: Sequence[int], global_counts: torch.Tensor
) -> list[torch.Tensor]:
    """Keep total mask mass unchanged while each source contributes half globally.

    veRL FSDP sums loss_mask across the DP group before microbatch splitting and
    divides the weighted token loss by this sum. Numeric masks are supported by
    the pinned veRL masked_sum implementation.
    """
    if global_counts.shape != (2,) or (global_counts <= 0).any():
        raise ValueError("Both sources must have supervised tokens in every global batch")
    weights = global_counts.sum().float() / (2 * global_counts.float())
    return [mask.float() * float(weights[source]) for mask, source in zip(masks, sources, strict=True)]
