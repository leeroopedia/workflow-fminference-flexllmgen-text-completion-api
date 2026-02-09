"""Tests for offloading policy configuration."""

import pytest
from unittest.mock import patch, MagicMock


def test_create_policy_imports():
    """Verify that the policy module can be imported."""
    # This tests that the module structure is correct, even without
    # FlexLLMGen installed.
    try:
        from src.models.policy import create_policy, create_compression_config
    except ImportError as e:
        if "flexllmgen" in str(e):
            pytest.skip("FlexLLMGen not installed")
        raise


def test_create_compression_config():
    """Test compression config creation with mock."""
    with patch("src.models.policy.CompressionConfig") as MockConfig:
        MockConfig.return_value = MagicMock()
        from src.models.policy import create_compression_config

        config = create_compression_config(
            num_bits=4, group_size=64, group_dim=0, symmetric=False
        )
        MockConfig.assert_called_once_with(
            num_bits=4, group_size=64, group_dim=0, symmetric=False
        )


def test_default_prompts_exist():
    """Verify that default example prompts are defined."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    # Import the module containing default prompts
    from scripts.run_completion import DEFAULT_PROMPTS

    assert isinstance(DEFAULT_PROMPTS, list)
    assert len(DEFAULT_PROMPTS) >= 1
    for prompt in DEFAULT_PROMPTS:
        assert isinstance(prompt, str)
        assert len(prompt) > 0
