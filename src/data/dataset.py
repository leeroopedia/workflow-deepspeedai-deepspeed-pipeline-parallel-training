"""
Dataset and data-loading utilities for pipeline parallel training.

Pipeline engines require an iterator that yields ``(input, label)`` tuples.
Only the first and last pipeline stages consume data; middle stages receive
activations from their neighbours.
"""

import logging
from typing import Iterator, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


class PipelineDataset(Dataset):
    """Synthetic token dataset for language-model-style pipeline training.

    Generates random integer sequences as inputs and shifted sequences as labels,
    mimicking a causal language modelling objective.

    Args:
        num_samples: Number of samples in the dataset.
        seq_length: Sequence length for each sample.
        vocab_size: Vocabulary size (tokens are sampled from ``[0, vocab_size)``).
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        num_samples: int,
        seq_length: int,
        vocab_size: int,
        seed: int = 42,
    ) -> None:
        self.num_samples = num_samples
        self.seq_length = seq_length
        self.vocab_size = vocab_size

        generator = torch.Generator().manual_seed(seed)
        self.data = torch.randint(
            0, vocab_size, (num_samples, seq_length + 1), generator=generator
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = self.data[idx]
        inputs = tokens[:-1]   # [seq_length]
        labels = tokens[1:]    # [seq_length]
        return inputs, labels


class RepeatingLoader:
    """Wraps a DataLoader to repeat indefinitely.

    Pipeline training consumes data continuously via ``train_batch()``.
    This wrapper restarts the underlying loader when it is exhausted.

    Args:
        loader: A ``torch.utils.data.DataLoader`` instance.
    """

    def __init__(self, loader: DataLoader) -> None:
        self.loader = loader
        self._iterator: Optional[Iterator] = None

    def __iter__(self) -> "RepeatingLoader":
        self._iterator = iter(self.loader)
        return self

    def __next__(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._iterator is None:
            self._iterator = iter(self.loader)
        try:
            return next(self._iterator)
        except StopIteration:
            self._iterator = iter(self.loader)
            return next(self._iterator)


def build_dataloader(
    num_samples: int,
    seq_length: int,
    vocab_size: int,
    micro_batch_size: int,
    seed: int = 42,
    num_workers: int = 0,
) -> RepeatingLoader:
    """Build a repeating data loader for pipeline training.

    Args:
        num_samples: Number of samples in the synthetic dataset.
        seq_length: Sequence length per sample.
        vocab_size: Vocabulary size.
        micro_batch_size: Micro-batch size per GPU per pipeline step.
        seed: Random seed for dataset generation.
        num_workers: Number of DataLoader worker processes.

    Returns:
        A ``RepeatingLoader`` that yields ``(inputs, labels)`` indefinitely.
    """
    dataset = PipelineDataset(
        num_samples=num_samples,
        seq_length=seq_length,
        vocab_size=vocab_size,
        seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=micro_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    logger.info(
        "Built dataloader: %d samples, seq_length=%d, micro_batch_size=%d",
        num_samples,
        seq_length,
        micro_batch_size,
    )
    return RepeatingLoader(loader)
