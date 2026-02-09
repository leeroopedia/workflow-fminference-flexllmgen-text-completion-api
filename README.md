# FlexLLMGen Text Completion API

> Programmatic text completion with OPT models using FlexLLMGen's three-tier memory offloading for GPU-constrained hardware.

## Overview

### What is this?

This workflow demonstrates how to use FlexLLMGen as a Python library to generate text completions with large OPT language models. It enables running models that would normally require multiple high-end GPUs on a single consumer-grade GPU by offloading model weights, KV cache, and activations across GPU, CPU RAM, and disk.

### Why use this?

Large language models like OPT-30B or OPT-175B require hundreds of gigabytes of memory, far exceeding the capacity of a single GPU. FlexLLMGen solves this by distributing tensors across a three-tier memory hierarchy (GPU, CPU, NVMe disk) with overlapped I/O to maintain throughput. Without this workflow, running these models would require expensive multi-GPU setups or cloud API access.

### When to use this?

Use this workflow when you want to:
- Run large OPT models on limited GPU hardware
- Build applications that call a generation API programmatically (not just CLI benchmarks)
- Need control over offloading percentages to tune the memory/speed trade-off

**Example use cases:**
- Few-shot question answering with large OPT models
- Information extraction from unstructured text
- Building custom inference services on a budget
- Prototyping LLM-powered applications before investing in multi-GPU infrastructure

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 1.12+
- A CUDA-capable GPU (any VRAM size; larger models offload to CPU/disk)
- For disk offloading: an NVMe SSD mounted at `~/flexllmgen_offload_dir`

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-fminference-flexllmgen-text-completion-api.git
cd workflow-fminference-flexllmgen-text-completion-api
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run with built-in example prompts (OPT-6.7B, all on GPU)
python scripts/run_completion.py

# Use a config file for OPT-30B with CPU offloading
python scripts/run_completion.py --config config/offloaded.yaml

# Provide custom prompts
python scripts/run_completion.py \
    --prompts "Question: What is the capital of France?\nAnswer:"

# See all options
python scripts/run_completion.py --help
```

---

## Project Structure

```
workflow-fminference-flexllmgen-text-completion-api/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml            # OPT-6.7B, all on GPU
│   └── offloaded.yaml          # OPT-30B, offloaded to CPU with compression
├── src/
│   ├── __init__.py
│   ├── environment/
│   │   ├── __init__.py
│   │   └── env_setup.py        # ExecutionEnv creation and teardown
│   ├── models/
│   │   ├── __init__.py
│   │   ├── policy.py           # Offloading policy and compression config
│   │   └── loader.py           # Tokenizer and OptLM model loading
│   └── inference/
│       ├── __init__.py
│       └── generator.py        # TextCompletionGenerator class
├── scripts/
│   └── run_completion.py       # Main CLI entry point
├── examples/
│   ├── few_shot_qa.py          # Few-shot Q&A example
│   └── information_extraction.py  # Structured extraction example
└── tests/
    ├── __init__.py
    └── test_policy.py          # Unit tests
```

**Why this structure?** This is an inference/serving workflow, so the code is organized by responsibility: `environment/` manages the hardware execution context, `models/` handles policy configuration and model loading, and `inference/` contains the generation pipeline. Config files are separated from code so users can switch between hardware setups without editing Python files.

---

## Configuration

Configuration can be provided via YAML files, CLI arguments, or both (CLI overrides YAML).

### YAML Config

```yaml
model:
  name: "facebook/opt-6.7b"
  weight_path: "~/opt_weights"

offloading:
  weights_gpu_percent: 100
  weights_cpu_percent: 0
  cache_gpu_percent: 100
  cache_cpu_percent: 0
  activations_gpu_percent: 100
  activations_cpu_percent: 0
  offload_dir: "~/flexllmgen_offload_dir"

generation:
  max_new_tokens: 32
  max_length: 128
  do_sample: true
  temperature: 0.7
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | HuggingFace model name (e.g., `facebook/opt-6.7b`, `facebook/opt-30b`) | `facebook/opt-6.7b` |
| `--percent` | Six integers: GPU/CPU % for weights, cache, activations | `100 0 100 0 100 0` |
| `--max-new-tokens` | Maximum tokens to generate per prompt | `32` |
| `--temperature` | Sampling temperature (higher = more random) | `0.7` |
| `--greedy` | Use greedy decoding instead of sampling | `false` |
| `--compress-weight` | Enable 4-bit weight quantization | `false` |
| `--compress-cache` | Enable 4-bit KV cache quantization | `false` |
| `--offload-dir` | Directory for disk-tier tensor storage | `~/flexllmgen_offload_dir` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow executes six steps:

1. **Prepare prompts** -- Construct text prompts as a list of strings. Few-shot formatting (providing examples before the query) generally improves output quality.

2. **Initialize execution environment** -- `ExecutionEnv.create()` sets up GPU, CPU, and disk device handles with background copy threads for overlapped I/O.

3. **Configure offloading policy** -- `Policy(...)` specifies what percentage of weights, KV cache, and activations live on each memory tier. For example, `--percent 0 100 0 100 100 0` puts all weights and cache on CPU while keeping activations on GPU.

4. **Load tokenizer and model** -- The HuggingFace `AutoTokenizer` handles text-to-token conversion. `OptLM` loads model weights distributed across the memory hierarchy per the policy.

5. **Tokenize and generate** -- Prompts are padded to uniform length and fed to `model.generate()`, which runs the prefill and autoregressive generation loop using FlexLLMGen's block schedule.

6. **Decode and shut down** -- Output token IDs are decoded back to text. `env.close_copy_threads()` releases background I/O threads.

### Offloading Strategies

| Scenario | `--percent` | Notes |
|----------|-------------|-------|
| All on GPU | `100 0 100 0 100 0` | Fastest, requires enough VRAM |
| Weights on CPU | `0 100 0 100 100 0` | Good for models slightly larger than VRAM |
| Full offload | `0 50 0 50 100 0` | Weights split between CPU and disk |
| With compression | Add `--compress-weight --compress-cache` | 4-bit quantization reduces memory ~4x |

### Programmatic Usage

```python
from src.environment.env_setup import create_execution_env, shutdown_env
from src.models.policy import create_policy
from src.models.loader import load_tokenizer, load_model
from src.inference.generator import TextCompletionGenerator

env = create_execution_env("~/flexllmgen_offload_dir")
policy = create_policy(gpu_batch_size=2, w_gpu_percent=100, cache_gpu_percent=100, act_gpu_percent=100)
tokenizer = load_tokenizer("facebook/opt-6.7b")
model = load_model("facebook/opt-6.7b", env, "~/opt_weights", policy)

generator = TextCompletionGenerator(tokenizer, model)
outputs = generator.generate(["What is the meaning of life?\nAnswer:"])
print(outputs[0])

shutdown_env(env)
```

---

## Development

### Running Tests

```bash
pytest tests/
```

### Code Style

The project follows standard Python conventions with type hints on all public function signatures.

---

## References

- [FlexLLMGen (FlexGen) Repository](https://github.com/FMInference/FlexLLMGen)
- [FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU](https://arxiv.org/abs/2303.06865)
- [OPT: Open Pre-trained Transformer Language Models](https://arxiv.org/abs/2205.01068)

---

## License

This workflow is provided for educational and reference purposes. FlexLLMGen is licensed under the Apache License 2.0. OPT model weights are subject to Meta's OPT license.
