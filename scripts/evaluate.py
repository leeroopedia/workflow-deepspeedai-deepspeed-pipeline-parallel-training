#!/usr/bin/env python3
"""
Evaluate a pipeline-parallel model checkpoint.

Usage:
    deepspeed --num_gpus 4 scripts/evaluate.py \\
        --config config/default.yaml \\
        --checkpoint checkpoints \\
        --tag step_500

    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import deepspeed

from src.data.dataset import build_dataloader
from src.models.pipeline_model import create_pipeline_model
from src.training.trainer import PipelineTrainer
from src.utils.config import build_deepspeed_config, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints",
        help="Directory containing checkpoints.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Checkpoint tag to load (default: latest).",
    )
    parser.add_argument(
        "--num_batches",
        type=int,
        default=10,
        help="Number of evaluation batches to run.",
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="Local rank for distributed training (set by deepspeed launcher).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    model_cfg = config["model"]
    data_cfg = config["data"]
    pipe_cfg = config["pipeline"]
    ds_config = build_deepspeed_config(config)

    model = create_pipeline_model(
        vocab_size=model_cfg["vocab_size"],
        hidden_size=model_cfg["hidden_size"],
        num_layers=model_cfg["num_layers"],
        num_attention_heads=model_cfg["num_attention_heads"],
        seq_length=data_cfg["seq_length"],
        num_stages=pipe_cfg["num_stages"],
        dropout=0.0,  # Disable dropout for evaluation
        partition_method=pipe_cfg.get("partition_method", "parameters"),
    )

    micro_batch_size = ds_config.get("train_micro_batch_size_per_gpu", 1)

    eval_loader = build_dataloader(
        num_samples=data_cfg.get("num_eval_samples", 1000),
        seq_length=data_cfg["seq_length"],
        vocab_size=model_cfg["vocab_size"],
        micro_batch_size=micro_batch_size,
        seed=123,
    )

    trainer = PipelineTrainer(
        model=model,
        ds_config=ds_config,
        train_iter=iter(eval_loader),  # Not used, but required for init
        eval_iter=iter(eval_loader),
        checkpoint_dir=args.checkpoint,
    )

    trainer.load_checkpoint(tag=args.tag)

    logger.info("Running evaluation for %d batches...", args.num_batches)
    total_loss = 0.0
    for batch_idx in range(1, args.num_batches + 1):
        loss = trainer.evaluate(step=batch_idx)
        if loss is not None:
            total_loss += loss.item()

    if trainer.engine.is_last_stage():
        avg_loss = total_loss / args.num_batches
        logger.info("Average eval loss over %d batches: %.4f", args.num_batches, avg_loss)


if __name__ == "__main__":
    main()
