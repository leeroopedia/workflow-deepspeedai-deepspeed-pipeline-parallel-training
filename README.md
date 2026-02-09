# DeepSpeed Pipeline Parallel Training

> Train large transformer models across multiple GPUs by distributing layers in a pipeline, using DeepSpeed's PipelineEngine.

## Overview

### What is this?

Pipeline parallelism splits a model's layers across multiple GPUs so that each GPU handles a different portion of the network. Micro-batches flow through the stages like an assembly line, allowing GPUs to work in parallel on different batches. This repository provides a ready-to-run workflow that wraps DeepSpeed's `PipelineModule` and `PipelineEngine` into a clean, configurable training pipeline for transformer language models.

### Why use this?

Training very large models on a single GPU is impossible when the model exceeds GPU memory. Even with optimizer-state partitioning (ZeRO), extremely deep models may not fit. Pipeline parallelism solves this by placing different layers on different GPUs, and DeepSpeed's 1F1B (one-forward-one-backward) schedule keeps all GPUs busy while minimizing idle "bubble" time. Without this workflow, setting up pipeline parallelism involves wiring together topology management, micro-batch scheduling, inter-stage communication, and activation checkpointing by hand.

### When to use this?

Use this workflow when:

- Your model has a sequential layer structure (e.g. a stack of transformer blocks)
- The model is too large to fit on a single GPU, even with ZeRO Stage 3
- You want to combine pipeline parallelism with data parallelism for higher throughput
- You have 2+ GPUs and want to train models with billions of parameters

**Example use cases:**
- Pre-training a GPT-style language model across 4–16 GPUs
- Fine-tuning a large transformer where each GPU holds a few layers
- Experimenting with pipeline schedules and activation checkpointing strategies

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- 2+ NVIDIA GPUs with CUDA support
- DeepSpeed 0.14+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-deepspeedai-deepspeed-pipeline-parallel-training.git
cd workflow-deepspeedai-deepspeed-pipeline-parallel-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train on 4 GPUs with default config
deepspeed --num_gpus 4 scripts/train.py --config config/default.yaml

# Quick debug run on 2 GPUs
deepspeed --num_gpus 2 scripts/train.py --config config/experiments/small_debug.yaml
```

---

## Project Structure

```
workflow-deepspeedai-deepspeed-pipeline-parallel-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                # Default training configuration
│   └── experiments/
│       └── small_debug.yaml        # Small config for quick debugging
├── src/
│   ├── data/
│   │   └── dataset.py              # Synthetic dataset and repeating loader
│   ├── models/
│   │   ├── layers.py               # Embedding, TransformerBlock, OutputHead
│   │   └── pipeline_model.py       # PipelineModule construction
│   ├── training/
│   │   └── trainer.py              # Training loop, eval, checkpointing
│   └── utils/
│       └── config.py               # YAML loading and DeepSpeed config builder
├── scripts/
│   ├── train.py                    # Main training entry point
│   └── evaluate.py                 # Checkpoint evaluation script
└── tests/
    ├── test_layers.py              # Layer shape and build tests
    ├── test_dataset.py             # Dataset and loader tests
    └── test_config.py              # Config builder tests
```

**Why this structure?** The repository follows standard ML training project conventions: `config/` for hyperparameters and experiment variants, `src/` for library code grouped by responsibility (data, models, training, utils), `scripts/` for CLI entry points, and `tests/` for unit tests. This separation makes it straightforward to swap in a real dataset, change the model architecture, or adjust training logic independently.

---

## Configuration

All settings live in YAML files under `config/`. The config has five sections:

### Key Parameters

| Section | Parameter | Description | Default |
|---------|-----------|-------------|---------|
| `model` | `hidden_size` | Transformer hidden dimension | `1024` |
| `model` | `num_layers` | Number of transformer blocks | `16` |
| `model` | `vocab_size` | Token vocabulary size | `32000` |
| `model` | `num_attention_heads` | Attention heads per block | `16` |
| `pipeline` | `num_stages` | Pipeline parallelism degree (number of GPUs for PP) | `4` |
| `pipeline` | `partition_method` | How layers are assigned to stages: `"parameters"` or `"uniform"` | `"parameters"` |
| `pipeline` | `activation_checkpoint_interval` | Checkpoint activations every N layers (0 = off) | `1` |
| `deepspeed` | `train_batch_size` | Global batch size across all GPUs | `32` |
| `deepspeed` | `train_micro_batch_size_per_gpu` | Micro-batch size per GPU per pipeline step | `1` |
| `deepspeed` | `zero_optimization.stage` | ZeRO stage (must be 0 or 1 with pipeline parallelism) | `0` |
| `training` | `num_steps` | Total training steps | `1000` |

### Creating experiment configs

Copy `config/default.yaml` and adjust values. Place experiment-specific files in `config/experiments/`:

```bash
cp config/default.yaml config/experiments/my_experiment.yaml
# Edit as needed, then:
deepspeed --num_gpus 4 scripts/train.py --config config/experiments/my_experiment.yaml
```

---

## Detailed Usage

### Step-by-step guide

The workflow follows five steps that map directly to DeepSpeed's pipeline parallelism API:

1. **Model Architecture Design** (`src/models/layers.py`): Define the model as a sequence of `LayerSpec` objects. Each spec defers construction so only the layers assigned to a given GPU are instantiated. The default model includes an `EmbeddingLayer`, N `TransformerBlock` layers, and an `OutputHead`.

2. **PipelineModule Construction** (`src/models/pipeline_model.py`): Wrap the layer specs in `deepspeed.runtime.pipe.module.PipelineModule`. This partitions layers across pipeline stages and sets up the communication grid.

3. **Configuration and Initialization** (`src/training/trainer.py`): Call `deepspeed.initialize()` with the `PipelineModule`. DeepSpeed detects the pipeline module and returns a `PipelineEngine` that manages micro-batch scheduling, activation transfer between stages, and gradient accumulation.

4. **Pipeline Training Loop**: Call `engine.train_batch()` in a loop. Each call processes one global batch through the full 1F1B pipeline schedule — splitting it into micro-batches, executing forward and backward passes across stages, and updating parameters.

5. **Checkpoint and Evaluation**: Save per-stage checkpoints with `engine.save_checkpoint()`. Evaluate using `engine.eval_batch()` which runs a forward-only inference schedule through the pipeline.

### Advanced Options

```bash
# Resume from a checkpoint
deepspeed --num_gpus 4 scripts/train.py --config config/default.yaml --resume

# Evaluate a saved checkpoint
deepspeed --num_gpus 4 scripts/evaluate.py \
    --config config/default.yaml \
    --checkpoint checkpoints \
    --tag step_500 \
    --num_batches 20
```

### Using a real dataset

Replace `src/data/dataset.py` with your own dataset class. The pipeline engine expects the data iterator to yield `(input_tensor, label_tensor)` tuples. Only the first and last pipeline stages consume data; middle stages receive activations from neighbours.

### Pipeline parallelism + data parallelism

If you have more GPUs than pipeline stages, DeepSpeed automatically uses the extra GPUs for data parallelism. For example, with 8 GPUs and `num_stages=4`, you get 4-stage pipeline parallelism × 2-way data parallelism.

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

Tests cover layer shapes, dataset correctness, and configuration building. They run on CPU without GPUs.

### Code Style

The codebase uses type hints throughout and follows PEP 8 conventions.

---

## References

- [DeepSpeed Pipeline Parallelism Tutorial](https://www.deepspeed.ai/tutorials/pipeline/)
- [DeepSpeed Configuration Documentation](https://www.deepspeed.ai/docs/config-json/)
- [DeepSpeed GitHub Repository](https://github.com/deepspeedai/DeepSpeed)
- [GPipe: Efficient Training of Giant Neural Networks (Huang et al., 2019)](https://arxiv.org/abs/1811.06965)

---

## License

This project is provided under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
