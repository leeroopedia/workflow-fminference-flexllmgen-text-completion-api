#!/usr/bin/env python3
"""
Run text completion with FlexLLMGen.

Generates text completions for a set of prompts using OPT models with
three-tier memory offloading across GPU, CPU, and disk.

Usage:
    # Run with defaults (OPT-6.7B, all on GPU):
    python scripts/run_completion.py

    # Use a specific model with offloading:
    python scripts/run_completion.py --model facebook/opt-30b \\
        --percent 0 100 0 100 100 0

    # Use a YAML config file:
    python scripts/run_completion.py --config config/offloaded.yaml

    # Provide custom prompts:
    python scripts/run_completion.py \\
        --prompts "What is the capital of France?" "Translate to Spanish: Hello"

    # See all options:
    python scripts/run_completion.py --help
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.environment.env_setup import create_execution_env, shutdown_env
from src.models.policy import create_policy
from src.models.loader import load_tokenizer, load_model
from src.inference.generator import TextCompletionGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


DEFAULT_PROMPTS = [
    (
        "Question: Where were the 2004 Olympics held?\n"
        "Answer: Athens, Greece\n"
        "Question: What is the longest river on the earth?\n"
        "Answer:"
    ),
    (
        'Extract the airport codes from this text.\n'
        'Text: "I want a flight from New York to San Francisco."\n'
        'Airport codes: JFK, SFO.\n'
        'Text: "I want you to book a flight from Phoenix to Las Vegas."\n'
        'Airport codes:'
    ),
]


def load_config(config_path: str) -> dict:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        A dictionary of configuration values.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML config file. CLI arguments override config values.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help='HuggingFace model name (default: "facebook/opt-6.7b").',
    )
    parser.add_argument(
        "--path",
        type=str,
        default=None,
        help="Path to cached model weights (default: ~/opt_weights).",
    )
    parser.add_argument(
        "--offload-dir",
        type=str,
        default=None,
        help="Directory for disk tensor offloading (default: ~/flexllmgen_offload_dir).",
    )
    parser.add_argument(
        "--percent",
        nargs=6,
        type=int,
        default=None,
        metavar=("W_GPU", "W_CPU", "C_GPU", "C_CPU", "A_GPU", "A_CPU"),
        help=(
            "Six integers: GPU/CPU percentages for weights, cache, activations. "
            "Remainder goes to disk. (default: 100 0 100 0 100 0)"
        ),
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        type=str,
        default=None,
        help="One or more text prompts to complete. Uses built-in examples if omitted.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Maximum tokens to generate per prompt (default: 32).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Maximum input sequence length with padding (default: 128).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (default: 0.7).",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Use greedy decoding instead of sampling.",
    )
    parser.add_argument(
        "--pin-weight",
        action="store_true",
        default=None,
        help="Pin weights in CPU memory.",
    )
    parser.add_argument(
        "--cpu-cache-compute",
        action="store_true",
        default=None,
        help="Compute attention on CPU.",
    )
    parser.add_argument(
        "--compress-weight",
        action="store_true",
        default=None,
        help="Enable 4-bit weight quantization.",
    )
    parser.add_argument(
        "--compress-cache",
        action="store_true",
        default=None,
        help="Enable 4-bit KV cache quantization.",
    )
    return parser.parse_args()


def resolve_config(args: argparse.Namespace) -> dict:
    """Merge YAML config with CLI overrides into a flat config dict.

    CLI arguments take precedence over the YAML file. Unset CLI values
    fall back to the config file, then to built-in defaults.

    Args:
        args: Parsed CLI arguments.

    Returns:
        A resolved configuration dictionary.
    """
    # Start with defaults
    cfg = {
        "model": "facebook/opt-6.7b",
        "path": "~/opt_weights",
        "offload_dir": "~/flexllmgen_offload_dir",
        "percent": [100, 0, 100, 0, 100, 0],
        "max_new_tokens": 32,
        "max_length": 128,
        "temperature": 0.7,
        "do_sample": True,
        "stop_on_newline": True,
        "overlap": True,
        "sep_layer": True,
        "pin_weight": True,
        "cpu_cache_compute": False,
        "compress_weight": False,
        "compress_cache": False,
        "num_bits": 4,
        "group_size": 64,
    }

    # Override from YAML config
    if args.config:
        file_cfg = load_config(args.config)
        model_cfg = file_cfg.get("model", {})
        offload_cfg = file_cfg.get("offloading", {})
        gen_cfg = file_cfg.get("generation", {})
        perf_cfg = file_cfg.get("performance", {})
        comp_cfg = file_cfg.get("compression", {})

        if model_cfg.get("name"):
            cfg["model"] = model_cfg["name"]
        if model_cfg.get("weight_path"):
            cfg["path"] = model_cfg["weight_path"]
        if offload_cfg.get("offload_dir"):
            cfg["offload_dir"] = offload_cfg["offload_dir"]
        if offload_cfg.get("weights_gpu_percent") is not None:
            cfg["percent"] = [
                offload_cfg.get("weights_gpu_percent", 100),
                offload_cfg.get("weights_cpu_percent", 0),
                offload_cfg.get("cache_gpu_percent", 100),
                offload_cfg.get("cache_cpu_percent", 0),
                offload_cfg.get("activations_gpu_percent", 100),
                offload_cfg.get("activations_cpu_percent", 0),
            ]
        for key in ["max_new_tokens", "max_length", "temperature", "do_sample", "stop_on_newline"]:
            if key in gen_cfg:
                cfg[key] = gen_cfg[key]
        for key in ["overlap", "sep_layer", "pin_weight", "cpu_cache_compute", "attn_sparsity"]:
            if key in perf_cfg:
                cfg[key] = perf_cfg[key]
        for key in ["compress_weight", "compress_cache", "num_bits", "group_size"]:
            if key in comp_cfg:
                cfg[key] = comp_cfg[key]

    # Override from CLI args
    if args.model is not None:
        cfg["model"] = args.model
    if args.path is not None:
        cfg["path"] = args.path
    if args.offload_dir is not None:
        cfg["offload_dir"] = args.offload_dir
    if args.percent is not None:
        cfg["percent"] = args.percent
    if args.max_new_tokens is not None:
        cfg["max_new_tokens"] = args.max_new_tokens
    if args.max_length is not None:
        cfg["max_length"] = args.max_length
    if args.temperature is not None:
        cfg["temperature"] = args.temperature
    if args.greedy:
        cfg["do_sample"] = False
    if args.pin_weight is not None:
        cfg["pin_weight"] = args.pin_weight
    if args.cpu_cache_compute is not None:
        cfg["cpu_cache_compute"] = args.cpu_cache_compute
    if args.compress_weight is not None:
        cfg["compress_weight"] = args.compress_weight
    if args.compress_cache is not None:
        cfg["compress_cache"] = args.compress_cache

    return cfg


def main() -> None:
    """Run the text completion workflow."""
    args = parse_args()
    cfg = resolve_config(args)

    prompts: List[str] = args.prompts if args.prompts else DEFAULT_PROMPTS
    pct = cfg["percent"]

    logger.info("=" * 60)
    logger.info("FlexLLMGen Text Completion")
    logger.info("=" * 60)
    logger.info("Model:          %s", cfg["model"])
    logger.info("Prompts:        %d", len(prompts))
    logger.info("Offloading:     W(%d%%GPU/%d%%CPU) C(%d%%GPU/%d%%CPU) A(%d%%GPU/%d%%CPU)",
                pct[0], pct[1], pct[2], pct[3], pct[4], pct[5])
    logger.info("Compression:    weight=%s cache=%s", cfg["compress_weight"], cfg["compress_cache"])
    logger.info("Generation:     max_new_tokens=%d temperature=%.2f do_sample=%s",
                cfg["max_new_tokens"], cfg["temperature"], cfg["do_sample"])
    logger.info("-" * 60)

    # Step 1: Initialize execution environment
    logger.info("[Step 1/5] Initializing execution environment...")
    env = create_execution_env(cfg["offload_dir"])

    try:
        # Step 2: Configure offloading policy
        logger.info("[Step 2/5] Configuring offloading policy...")
        policy = create_policy(
            gpu_batch_size=len(prompts),
            num_gpu_batches=1,
            w_gpu_percent=pct[0],
            w_cpu_percent=pct[1],
            cache_gpu_percent=pct[2],
            cache_cpu_percent=pct[3],
            act_gpu_percent=pct[4],
            act_cpu_percent=pct[5],
            overlap=cfg.get("overlap", True),
            sep_layer=cfg.get("sep_layer", True),
            pin_weight=cfg.get("pin_weight", True),
            cpu_cache_compute=cfg.get("cpu_cache_compute", False),
            compress_weight=cfg.get("compress_weight", False),
            compress_cache=cfg.get("compress_cache", False),
            num_bits=cfg.get("num_bits", 4),
            group_size=cfg.get("group_size", 64),
        )

        # Step 3: Load tokenizer and model
        logger.info("[Step 3/5] Loading tokenizer and model...")
        tokenizer = load_tokenizer(cfg["model"])
        model = load_model(cfg["model"], env, cfg["path"], policy)

        # Step 4: Generate completions
        logger.info("[Step 4/5] Generating completions...")
        generator = TextCompletionGenerator(tokenizer, model)
        outputs = generator.generate(
            prompts=prompts,
            max_new_tokens=cfg["max_new_tokens"],
            max_length=cfg["max_length"],
            do_sample=cfg["do_sample"],
            temperature=cfg["temperature"],
            stop_on_newline=cfg.get("stop_on_newline", True),
        )

        # Step 5: Display results
        logger.info("[Step 5/5] Results:")
        print("\n" + "=" * 70)
        print("COMPLETIONS")
        print("=" * 70)
        for i, output in enumerate(outputs):
            print(f"\n--- Prompt {i + 1} ---")
            print(output)
        print("\n" + "=" * 70)

    finally:
        # Always clean up
        logger.info("Shutting down...")
        shutdown_env(env)

    logger.info("Done.")


if __name__ == "__main__":
    main()
