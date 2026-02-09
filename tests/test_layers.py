"""Unit tests for model layer definitions."""

import torch
import pytest

from src.models.layers import EmbeddingLayer, TransformerBlock, OutputHead, build_layer_specs


def test_embedding_layer_shape():
    layer = EmbeddingLayer(vocab_size=100, hidden_size=64, seq_length=32, dropout=0.0)
    input_ids = torch.randint(0, 100, (2, 32))
    out = layer(input_ids)
    assert out.shape == (2, 32, 64)


def test_transformer_block_shape():
    block = TransformerBlock(hidden_size=64, num_attention_heads=4, dropout=0.0)
    x = torch.randn(2, 32, 64)
    out = block(x)
    assert out.shape == (2, 32, 64)


def test_output_head_shape():
    head = OutputHead(hidden_size=64, vocab_size=100)
    x = torch.randn(2, 32, 64)
    out = head(x)
    assert out.shape == (2, 32, 100)


def test_build_layer_specs_count():
    specs = build_layer_specs(
        vocab_size=100,
        hidden_size=64,
        num_layers=4,
        num_attention_heads=4,
        seq_length=32,
        dropout=0.0,
    )
    # 1 embedding + 4 transformer blocks + 1 output head
    assert len(specs) == 6


def test_layer_specs_are_buildable():
    specs = build_layer_specs(
        vocab_size=100,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=4,
        seq_length=16,
    )
    for spec in specs:
        module = spec.build()
        assert isinstance(module, torch.nn.Module)
