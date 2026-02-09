#!/usr/bin/env python3
"""
Train a transformer model using DeepSpeed pipeline parallelism.

Usage:
    # Launch on 4 GPUs with default config:
    deepspeed --num_gpus 4 scripts/train.py --config config/default.yaml

    # Quick debug run on 2 GPUs:
    deepspeed --num_gpus 2 scripts/train.py --config config/experiments/small_debug.yaml

    # Resume from checkpoint:
    deepspeed --num_gpus 4 scripts/train.py --config config/default.yaml --resume

    # Show all options:
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from the project root.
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
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint.",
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
    train_cfg = config["training"]

    ds_config = build_deepspeed_config(config)

    # ------------------------------------------------------------------ #
    # Step 1 & 2: Build the PipelineModule                               #
    # ------------------------------------------------------------------ #
    logger.info("Building PipelineModule (%d stages)...", pipe_cfg["num_stages"])
    model = create_pipeline_model(
        vocab_size=model_cfg["vocab_size"],
        hidden_size=model_cfg["hidden_size"],
        num_layers=model_cfg["num_layers"],
        num_attention_heads=model_cfg["num_attention_heads"],
        seq_length=data_cfg["seq_length"],
        num_stages=pipe_cfg["num_stages"],
        dropout=model_cfg.get("dropout", 0.1),
        partition_method=pipe_cfg.get("partition_method", "parameters"),
        activation_checkpoint_interval=pipe_cfg.get(
            "activation_checkpoint_interval", 0
        ),
    )

    # ------------------------------------------------------------------ #
    # Step 3: Build data iterators                                       #
    # ------------------------------------------------------------------ #
    micro_batch_size = ds_config.get("train_micro_batch_size_per_gpu", 1)

    train_loader = build_dataloader(
        num_samples=data_cfg["num_train_samples"],
        seq_length=data_cfg["seq_length"],
        vocab_size=model_cfg["vocab_size"],
        micro_batch_size=micro_batch_size,
        seed=42,
    )

    eval_loader = build_dataloader(
        num_samples=data_cfg.get("num_eval_samples", 1000),
        seq_length=data_cfg["seq_length"],
        vocab_size=model_cfg["vocab_size"],
        micro_batch_size=micro_batch_size,
        seed=123,
    )

    # ------------------------------------------------------------------ #
    # Step 4: Initialise engine and train                                #
    # ------------------------------------------------------------------ #
    trainer = PipelineTrainer(
        model=model,
        ds_config=ds_config,
        train_iter=iter(train_loader),
        eval_iter=iter(eval_loader),
        checkpoint_dir=train_cfg.get("checkpoint_dir", "checkpoints"),
    )

    if args.resume:
        trainer.load_checkpoint()

    trainer.train(
        num_steps=train_cfg["num_steps"],
        log_interval=train_cfg.get("log_interval", 10),
        eval_interval=train_cfg.get("eval_interval", 200),
        checkpoint_interval=train_cfg.get("checkpoint_interval", 500),
    )


if __name__ == "__main__":
    main()
