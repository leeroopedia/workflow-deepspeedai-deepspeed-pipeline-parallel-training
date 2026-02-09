"""
Configuration utilities for loading YAML configs and building DeepSpeed configs.
"""

import copy
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file is not valid YAML.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    logger.info("Loaded config from %s", config_path)
    return config


def build_deepspeed_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Build a DeepSpeed-compatible configuration dictionary from the workflow config.

    Extracts the ``deepspeed`` section and injects pipeline-specific settings
    that DeepSpeed expects at the top level.

    Args:
        config: Full workflow configuration dictionary (with ``deepspeed``,
            ``pipeline``, and ``training`` sections).

    Returns:
        Dictionary suitable for passing as ``config`` to ``deepspeed.initialize()``.
    """
    ds_config: Dict[str, Any] = copy.deepcopy(config.get("deepspeed", {}))

    pipeline_cfg = config.get("pipeline", {})
    activation_ckpt_interval = pipeline_cfg.get("activation_checkpoint_interval", 0)

    if activation_ckpt_interval > 0:
        ds_config.setdefault("pipeline", {})
        ds_config["pipeline"]["activation_checkpoint_interval"] = activation_ckpt_interval

    # Ensure ZeRO stage is compatible with pipeline parallelism (0 or 1 only).
    zero_cfg = ds_config.get("zero_optimization", {})
    zero_stage = zero_cfg.get("stage", 0)
    if zero_stage > 1:
        logger.warning(
            "ZeRO Stage %d is incompatible with pipeline parallelism. "
            "Falling back to ZeRO Stage 1.",
            zero_stage,
        )
        ds_config["zero_optimization"]["stage"] = 1

    return ds_config
