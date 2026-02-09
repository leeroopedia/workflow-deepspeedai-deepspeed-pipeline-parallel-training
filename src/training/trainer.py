"""
Training orchestrator for DeepSpeed pipeline parallel training.

Wraps the ``PipelineEngine`` lifecycle: initialisation, training loop,
evaluation, and checkpointing.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import deepspeed
import torch

logger = logging.getLogger(__name__)


class PipelineTrainer:
    """High-level trainer for pipeline parallel training.

    Args:
        model: A ``PipelineModule`` (not yet wrapped by DeepSpeed).
        ds_config: DeepSpeed configuration dictionary.
        train_iter: Repeating iterator yielding ``(inputs, labels)``.
        eval_iter: Optional evaluation iterator.
        checkpoint_dir: Directory for saving checkpoints.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        ds_config: Dict[str, Any],
        train_iter: Iterator,
        eval_iter: Optional[Iterator] = None,
        checkpoint_dir: str = "checkpoints",
    ) -> None:
        self.ds_config = ds_config
        self.train_iter = train_iter
        self.eval_iter = eval_iter
        self.checkpoint_dir = Path(checkpoint_dir)

        # deepspeed.initialize() detects PipelineModule and returns a PipelineEngine.
        self.engine, self.optimizer, _, self.lr_scheduler = deepspeed.initialize(
            model=model,
            model_parameters=model.parameters(),
            config=ds_config,
        )

        logger.info(
            "PipelineEngine initialised: stage %d / %d, micro_batch_size=%d, "
            "gradient_accumulation_steps=%d",
            self.engine.stage_id,
            self.engine.num_stages,
            self.engine.micro_batch_size,
            self.engine.gradient_accumulation_steps(),
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        num_steps: int,
        log_interval: int = 10,
        eval_interval: int = 200,
        checkpoint_interval: int = 500,
    ) -> None:
        """Run the training loop for a fixed number of steps.

        Args:
            num_steps: Total number of training steps to run.
            log_interval: Print loss every *N* steps.
            eval_interval: Run evaluation every *N* steps.
            checkpoint_interval: Save a checkpoint every *N* steps.
        """
        self.engine.train()
        logger.info("Starting training for %d steps", num_steps)

        for step in range(1, num_steps + 1):
            loss = self.engine.train_batch(data_iter=self.train_iter)

            if step % log_interval == 0:
                self._log_step(step, loss)

            if eval_interval > 0 and self.eval_iter is not None and step % eval_interval == 0:
                self.evaluate(step)

            if checkpoint_interval > 0 and step % checkpoint_interval == 0:
                self.save_checkpoint(tag=f"step_{step}")

        # Final checkpoint
        self.save_checkpoint(tag="final")
        logger.info("Training complete after %d steps", num_steps)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, step: Optional[int] = None) -> Optional[torch.Tensor]:
        """Run a single evaluation batch through the pipeline.

        Args:
            step: Current training step (for logging only).

        Returns:
            Evaluation loss tensor, or ``None`` on non-last stages.
        """
        self.engine.eval()
        eval_loss = self.engine.eval_batch(
            data_iter=self.eval_iter,
            compute_loss=True,
            reduce_output="avg",
        )
        self.engine.train()

        if self.engine.is_last_stage():
            step_str = f" at step {step}" if step is not None else ""
            logger.info("Eval loss%s: %.4f", step_str, eval_loss.item())

        return eval_loss

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, tag: str = "latest") -> None:
        """Save an engine checkpoint.

        Args:
            tag: Identifier for this checkpoint (e.g. ``"step_500"``).
        """
        save_dir = str(self.checkpoint_dir)
        self.engine.save_checkpoint(save_dir, tag=tag)
        logger.info("Saved checkpoint: %s/%s", save_dir, tag)

    def load_checkpoint(self, tag: Optional[str] = None) -> None:
        """Load an engine checkpoint.

        Args:
            tag: Checkpoint tag to load. If ``None``, loads the latest.
        """
        load_dir = str(self.checkpoint_dir)
        _, client_state = self.engine.load_checkpoint(load_dir, tag=tag)
        logger.info("Loaded checkpoint from %s (tag=%s)", load_dir, tag)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _log_step(self, step: int, loss: torch.Tensor) -> None:
        """Log training metrics for a step."""
        lr = self.engine.get_lr()[0] if hasattr(self.engine, "get_lr") else 0.0
        if self.engine.is_last_stage():
            logger.info(
                "Step %d | loss: %.4f | lr: %.2e",
                step,
                loss.item(),
                lr,
            )
