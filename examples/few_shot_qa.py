#!/usr/bin/env python3
"""
Example: Few-shot question answering with FlexLLMGen.

Demonstrates how to construct few-shot prompts and generate answers
using the FlexLLMGen text completion API. This example runs OPT-6.7B
with all tensors on GPU (no offloading).

Usage:
    python examples/few_shot_qa.py
    python examples/few_shot_qa.py --model facebook/opt-30b --percent 0 100 0 100 100 0
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.environment.env_setup import create_execution_env, shutdown_env
from src.models.policy import create_policy
from src.models.loader import load_tokenizer, load_model
from src.inference.generator import TextCompletionGenerator


def main():
    model_name = "facebook/opt-6.7b"
    weight_path = "~/opt_weights"
    offload_dir = "~/flexllmgen_offload_dir"

    # Few-shot Q&A prompts
    prompts = [
        (
            "Question: Where were the 2004 Olympics held?\n"
            "Answer: Athens, Greece\n"
            "Question: What is the longest river on the earth?\n"
            "Answer:"
        ),
        (
            "Question: Who wrote Romeo and Juliet?\n"
            "Answer: William Shakespeare\n"
            "Question: What is the chemical symbol for water?\n"
            "Answer:"
        ),
    ]

    # Setup
    env = create_execution_env(offload_dir)

    try:
        policy = create_policy(
            gpu_batch_size=len(prompts),
            num_gpu_batches=1,
            w_gpu_percent=100,
            w_cpu_percent=0,
            cache_gpu_percent=100,
            cache_cpu_percent=0,
            act_gpu_percent=100,
            act_cpu_percent=0,
        )

        tokenizer = load_tokenizer(model_name)
        model = load_model(model_name, env, weight_path, policy)

        generator = TextCompletionGenerator(tokenizer, model)
        outputs = generator.generate(
            prompts,
            max_new_tokens=32,
            temperature=0.7,
            stop_on_newline=True,
        )

        print("\nResults:")
        print("-" * 60)
        for i, output in enumerate(outputs):
            print(f"[{i + 1}] {output}")
            print("-" * 60)

    finally:
        shutdown_env(env)


if __name__ == "__main__":
    main()
