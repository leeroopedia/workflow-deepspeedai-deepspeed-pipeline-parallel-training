"""
Pipeline model construction using DeepSpeed's ``PipelineModule``.
"""

import logging
from typing import Callable, Optional

import torch.nn as nn
from deepspeed.runtime.pipe.module import PipelineModule

from src.models.layers import build_layer_specs

logger = logging.getLogger(__name__)


def create_pipeline_model(
    vocab_size: int,
    hidden_size: int,
    num_layers: int,
    num_attention_heads: int,
    seq_length: int,
    num_stages: int,
    loss_fn: Optional[Callable] = None,
    dropout: float = 0.1,
    partition_method: str = "parameters",
    activation_checkpoint_interval: int = 0,
) -> PipelineModule:
    """Construct a ``PipelineModule`` from layer specifications.

    Args:
        vocab_size: Token vocabulary size.
        hidden_size: Transformer hidden dimension.
        num_layers: Number of transformer blocks.
        num_attention_heads: Number of attention heads per block.
        seq_length: Maximum input sequence length.
        num_stages: Number of pipeline stages (GPUs for pipeline parallelism).
        loss_fn: Loss function with signature ``loss_fn(logits, labels)``.
            If ``None`` a cross-entropy loss reshaped for language modelling is
            used.
        dropout: Dropout probability.
        partition_method: How to assign layers to stages.
            ``"parameters"`` balances by parameter count,
            ``"uniform"`` distributes layers evenly.
        activation_checkpoint_interval: Checkpoint activations every *N*
            layers to trade compute for memory. ``0`` disables checkpointing.

    Returns:
        A ``PipelineModule`` ready for ``deepspeed.initialize()``.
    """
    layer_specs = build_layer_specs(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_attention_heads=num_attention_heads,
        seq_length=seq_length,
        dropout=dropout,
    )

    if loss_fn is None:
        loss_fn = _cross_entropy_loss

    model = PipelineModule(
        layers=layer_specs,
        num_stages=num_stages,
        loss_fn=loss_fn,
        partition_method=partition_method,
        activation_checkpoint_interval=activation_checkpoint_interval,
    )

    logger.info(
        "Created PipelineModule: %d layers across %d stages (partition=%s, ckpt_interval=%d)",
        len(layer_specs),
        num_stages,
        partition_method,
        activation_checkpoint_interval,
    )
    return model


def _cross_entropy_loss(logits, labels):
    """Cross-entropy loss for language modelling.

    Reshapes logits from ``(batch, seq, vocab)`` to ``(batch*seq, vocab)``
    and labels from ``(batch, seq)`` to ``(batch*seq,)`` before computing
    the loss.
    """
    import torch
    import torch.nn.functional as F

    logits = logits.view(-1, logits.size(-1))
    labels = labels.view(-1)
    return F.cross_entropy(logits, labels)
