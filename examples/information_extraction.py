#!/usr/bin/env python3
"""
Example: Information extraction with FlexLLMGen.

Demonstrates using OPT models for structured information extraction
tasks such as extracting airport codes, named entities, or key data
from unstructured text.

Usage:
    python examples/information_extraction.py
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

    # Information extraction prompts with in-context examples
    prompts = [
        (
            'Extract the airport codes from this text.\n'
            'Text: "I want a flight from New York to San Francisco."\n'
            'Airport codes: JFK, SFO.\n'
            'Text: "I want you to book a flight from Phoenix to Las Vegas."\n'
            'Airport codes:'
        ),
        (
            'Extract the company names from this text.\n'
            'Text: "Apple and Microsoft announced a joint partnership."\n'
            'Company names: Apple, Microsoft\n'
            'Text: "Tesla acquired a small startup called DeepScale."\n'
            'Company names:'
        ),
    ]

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
            temperature=0.3,
            stop_on_newline=True,
        )

        print("\nExtracted Information:")
        print("-" * 60)
        for i, output in enumerate(outputs):
            print(f"[{i + 1}] {output}")
            print("-" * 60)

    finally:
        shutdown_env(env)


if __name__ == "__main__":
    main()
