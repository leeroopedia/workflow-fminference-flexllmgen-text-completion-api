"""
Model and tokenizer loading.

Handles initialization of the HuggingFace tokenizer and the FlexLLMGen
OptLM model with weights distributed across the memory hierarchy.
"""

import logging
from typing import Optional

from transformers import AutoTokenizer
from flexllmgen.flex_opt import OptLM, Policy, ExecutionEnv

logger = logging.getLogger(__name__)


def load_tokenizer(
    model_name: str = "facebook/opt-30b",
    padding_side: str = "left",
) -> AutoTokenizer:
    """Load and configure the OPT tokenizer.

    Args:
        model_name: HuggingFace model identifier for the tokenizer.
        padding_side: Side to pad sequences on. Use "left" for decoder-only
            models like OPT so that the generation position is always
            at the end of the sequence.

    Returns:
        A configured AutoTokenizer instance with add_bos_token disabled.
    """
    logger.info("Loading tokenizer: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side=padding_side)
    tokenizer.add_bos_token = False
    logger.info("Tokenizer loaded (vocab_size=%d)", tokenizer.vocab_size)
    return tokenizer


def load_model(
    model_name: str,
    env: ExecutionEnv,
    weight_path: str,
    policy: Policy,
) -> OptLM:
    """Load an OPT model with FlexLLMGen offloading.

    Initializes the OptLM model, downloading weights from HuggingFace Hub
    if they are not already cached at weight_path.

    Args:
        model_name: HuggingFace model identifier (e.g., "facebook/opt-6.7b").
        env: The execution environment with GPU/CPU/disk handles.
        weight_path: Local directory for storing/loading numpy weights.
        policy: The offloading policy controlling memory placement.

    Returns:
        An initialized OptLM model ready for generation.
    """
    logger.info("Loading model: %s (weights from %s)", model_name, weight_path)
    model = OptLM(model_name, env, weight_path, policy)
    logger.info("Model loaded successfully")
    return model
