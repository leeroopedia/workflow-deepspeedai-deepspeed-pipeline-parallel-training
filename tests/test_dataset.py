"""Unit tests for the dataset and data loading utilities."""

import torch
import pytest

from src.data.dataset import PipelineDataset, RepeatingLoader
from torch.utils.data import DataLoader


def test_pipeline_dataset_length():
    ds = PipelineDataset(num_samples=100, seq_length=32, vocab_size=1000)
    assert len(ds) == 100


def test_pipeline_dataset_shapes():
    ds = PipelineDataset(num_samples=10, seq_length=16, vocab_size=500)
    inputs, labels = ds[0]
    assert inputs.shape == (16,)
    assert labels.shape == (16,)


def test_pipeline_dataset_vocab_range():
    ds = PipelineDataset(num_samples=10, seq_length=16, vocab_size=50)
    inputs, labels = ds[0]
    assert inputs.max() < 50
    assert labels.max() < 50


def test_repeating_loader_cycles():
    ds = PipelineDataset(num_samples=4, seq_length=8, vocab_size=100)
    loader = DataLoader(ds, batch_size=2, drop_last=True)
    repeating = RepeatingLoader(loader)
    it = iter(repeating)

    # Dataset has 4 samples, batch_size=2 → 2 batches per epoch.
    # Drawing 5 batches should wrap around.
    for _ in range(5):
        inputs, labels = next(it)
        assert inputs.shape == (2, 8)
