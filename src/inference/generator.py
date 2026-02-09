"""
Text completion generator.

Orchestrates the full inference pipeline: tokenization, generation,
and decoding. This is the main entry point for programmatic use.
"""

import logging
from typing import List, Optional

import numpy as np
from transformers import AutoTokenizer
from flexllmgen.flex_opt import OptLM

logger = logging.getLogger(__name__)


class TextCompletionGenerator:
    """Generate text completions using FlexLLMGen's OPT inference.

    This class wraps the tokenization, generation, and decoding steps
    into a simple interface. It holds references to the tokenizer and
    model, and provides a `generate` method that accepts plain text
    prompts and returns completed text.

    Example:
        >>> generator = TextCompletionGenerator(tokenizer, model)
        >>> results = generator.generate(
        ...     ["Question: What is the capital of France?\\nAnswer:"],
        ...     max_new_tokens=16,
        ... )
        >>> print(results[0])
    """

    def __init__(self, tokenizer: AutoTokenizer, model: OptLM) -> None:
        """Initialize the generator.

        Args:
            tokenizer: A configured HuggingFace tokenizer.
            model: A loaded FlexLLMGen OptLM model.
        """
        self.tokenizer = tokenizer
        self.model = model

    def _get_stop_token(self, stop_string: str = "\n") -> int:
        """Get the token ID for a stop string.

        Args:
            stop_string: The string whose first token ID is used as the
                stop token during generation.

        Returns:
            The integer token ID.
        """
        return self.tokenizer(stop_string).input_ids[0]

    def generate(
        self,
        prompts: List[str],
        max_new_tokens: int = 32,
        max_length: int = 128,
        do_sample: bool = True,
        temperature: float = 0.7,
        stop_on_newline: bool = True,
    ) -> List[str]:
        """Generate text completions for a batch of prompts.

        Tokenizes the input prompts with left-padding to a uniform length,
        runs autoregressive generation via the FlexLLMGen block schedule,
        and decodes the output tokens back to text.

        Args:
            prompts: List of text prompts to complete.
            max_new_tokens: Maximum number of new tokens to generate.
            max_length: Maximum input sequence length (prompts are padded
                or truncated to this length).
            do_sample: If True, sample from the token distribution.
                If False, use greedy decoding.
            temperature: Sampling temperature (higher = more random).
                Only used when do_sample is True.
            stop_on_newline: If True, stop generation at the first
                newline token.

        Returns:
            A list of completed text strings, one per input prompt.
        """
        logger.info(
            "Generating completions for %d prompt(s) "
            "(max_new_tokens=%d, do_sample=%s, temperature=%.2f)",
            len(prompts),
            max_new_tokens,
            do_sample,
            temperature,
        )

        # Tokenize with padding to uniform length
        inputs = self.tokenizer(
            prompts, padding="max_length", max_length=max_length
        )

        # Determine stop token
        stop: Optional[int] = None
        if stop_on_newline:
            stop = self._get_stop_token("\n")
            logger.debug("Using stop token: %d (newline)", stop)

        # Run generation
        output_ids: np.ndarray = self.model.generate(
            inputs.input_ids,
            do_sample=do_sample,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            stop=stop,
        )

        # Decode output tokens to text
        outputs = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)

        logger.info("Generation complete: %d output(s)", len(outputs))
        return outputs
