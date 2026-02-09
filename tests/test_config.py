"""Unit tests for configuration utilities."""

import pytest

from src.utils.config import build_deepspeed_config


def test_build_ds_config_basic():
    config = {
        "deepspeed": {
            "train_batch_size": 8,
            "optimizer": {"type": "Adam", "params": {"lr": 0.001}},
            "zero_optimization": {"stage": 0},
        },
        "pipeline": {
            "activation_checkpoint_interval": 0,
        },
    }
    ds_cfg = build_deepspeed_config(config)
    assert ds_cfg["train_batch_size"] == 8
    assert ds_cfg["zero_optimization"]["stage"] == 0


def test_build_ds_config_injects_activation_checkpoint():
    config = {
        "deepspeed": {
            "train_batch_size": 4,
            "zero_optimization": {"stage": 0},
        },
        "pipeline": {
            "activation_checkpoint_interval": 2,
        },
    }
    ds_cfg = build_deepspeed_config(config)
    assert ds_cfg["pipeline"]["activation_checkpoint_interval"] == 2


def test_build_ds_config_clamps_zero_stage():
    config = {
        "deepspeed": {
            "train_batch_size": 4,
            "zero_optimization": {"stage": 3},
        },
        "pipeline": {},
    }
    ds_cfg = build_deepspeed_config(config)
    assert ds_cfg["zero_optimization"]["stage"] == 1
