"""
Layer definitions for the pipeline-parallel transformer model.

Layers are defined using ``deepspeed.pipe.LayerSpec`` for deferred
construction — each pipeline stage only instantiates the layers it owns.
"""

import logging
from typing import List

import torch
import torch.nn as nn
from deepspeed.pipe import LayerSpec

logger = logging.getLogger(__name__)


class EmbeddingLayer(nn.Module):
    """Token embedding followed by positional embedding.

    Args:
        vocab_size: Size of the token vocabulary.
        hidden_size: Embedding / hidden dimension.
        seq_length: Maximum sequence length for positional embeddings.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        seq_length: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, hidden_size)
        self.position_embed = nn.Embedding(seq_length, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.seq_length = seq_length

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed tokens and add positional encodings.

        Args:
            input_ids: Integer token ids of shape ``(batch, seq_length)``.

        Returns:
            Embeddings of shape ``(batch, seq_length, hidden_size)``.
        """
        seq_len = input_ids.size(1)
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_embed(input_ids) + self.position_embed(positions)
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """A single transformer encoder block (pre-norm style).

    Args:
        hidden_size: Hidden / embedding dimension.
        num_attention_heads: Number of attention heads.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.GELU(),
            nn.Linear(4 * hidden_size, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply self-attention and feed-forward with residual connections.

        Args:
            x: Hidden states of shape ``(batch, seq_length, hidden_size)``.

        Returns:
            Transformed hidden states of the same shape.
        """
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + h

        h = self.norm2(x)
        h = self.ffn(h)
        x = x + h
        return x


class OutputHead(nn.Module):
    """Final layer norm and linear projection to vocabulary logits.

    Args:
        hidden_size: Hidden dimension.
        vocab_size: Vocabulary size for the output projection.
    """

    def __init__(self, hidden_size: int, vocab_size: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.proj = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project hidden states to vocabulary logits.

        Args:
            x: Hidden states of shape ``(batch, seq_length, hidden_size)``.

        Returns:
            Logits of shape ``(batch, seq_length, vocab_size)``.
        """
        return self.proj(self.norm(x))


def build_layer_specs(
    vocab_size: int,
    hidden_size: int,
    num_layers: int,
    num_attention_heads: int,
    seq_length: int,
    dropout: float = 0.1,
) -> List[LayerSpec]:
    """Build a list of ``LayerSpec`` objects for a transformer pipeline model.

    The resulting list contains:
      1. One ``EmbeddingLayer``
      2. ``num_layers`` ``TransformerBlock`` layers
      3. One ``OutputHead``

    Args:
        vocab_size: Vocabulary size.
        hidden_size: Hidden dimension.
        num_layers: Number of transformer blocks.
        num_attention_heads: Number of attention heads.
        seq_length: Maximum sequence length.
        dropout: Dropout probability.

    Returns:
        Ordered list of ``LayerSpec`` instances suitable for ``PipelineModule``.
    """
    specs: List[LayerSpec] = []

    # Embedding
    specs.append(
        LayerSpec(EmbeddingLayer, vocab_size, hidden_size, seq_length, dropout)
    )

    # Transformer blocks
    for _ in range(num_layers):
        specs.append(
            LayerSpec(TransformerBlock, hidden_size, num_attention_heads, dropout)
        )

    # Output head
    specs.append(LayerSpec(OutputHead, hidden_size, vocab_size))

    logger.info(
        "Built %d layer specs: 1 Embedding + %d TransformerBlocks + 1 OutputHead",
        len(specs),
        num_layers,
    )
    return specs
