"""
Offloading policy configuration.

The Policy dataclass controls how model weights, KV cache, and activations
are distributed across the GPU-CPU-disk memory hierarchy. This module
provides a helper to build a Policy from a configuration dictionary.
"""

import logging
from typing import Dict, Any

from flexllmgen.flex_opt import Policy
from flexllmgen.compression import CompressionConfig

logger = logging.getLogger(__name__)


def create_compression_config(
    num_bits: int = 4,
    group_size: int = 64,
    group_dim: int = 0,
    symmetric: bool = False,
) -> CompressionConfig:
    """Create a group-wise quantization configuration.

    Args:
        num_bits: Quantization bit-width (default 4).
        group_size: Number of elements per quantization group.
        group_dim: Dimension along which to group elements.
        symmetric: Whether to use symmetric quantization.

    Returns:
        A CompressionConfig instance.
    """
    return CompressionConfig(
        num_bits=num_bits,
        group_size=group_size,
        group_dim=group_dim,
        symmetric=symmetric,
    )


def create_policy(
    gpu_batch_size: int,
    num_gpu_batches: int = 1,
    w_gpu_percent: float = 100,
    w_cpu_percent: float = 0,
    cache_gpu_percent: float = 100,
    cache_cpu_percent: float = 0,
    act_gpu_percent: float = 100,
    act_cpu_percent: float = 0,
    overlap: bool = True,
    sep_layer: bool = True,
    pin_weight: bool = True,
    cpu_cache_compute: bool = False,
    attn_sparsity: float = 1.0,
    compress_weight: bool = False,
    compress_cache: bool = False,
    num_bits: int = 4,
    group_size: int = 64,
) -> Policy:
    """Create an offloading policy for FlexLLMGen.

    Configures how tensors are distributed across the three-tier memory
    hierarchy (GPU, CPU, disk). Percentages for each tensor type
    (weights, cache, activations) should sum to <= 100; the remainder
    is placed on disk.

    Args:
        gpu_batch_size: Number of sequences per GPU micro-batch.
        num_gpu_batches: Number of micro-batches to pipeline.
        w_gpu_percent: Percentage of weights on GPU.
        w_cpu_percent: Percentage of weights on CPU.
        cache_gpu_percent: Percentage of KV cache on GPU.
        cache_cpu_percent: Percentage of KV cache on CPU.
        act_gpu_percent: Percentage of activations on GPU.
        act_cpu_percent: Percentage of activations on CPU.
        overlap: Overlap I/O with compute for better throughput.
        sep_layer: Separate attention and MLP as distinct layers.
        pin_weight: Use pinned memory for CPU weights.
        cpu_cache_compute: Compute attention on CPU.
        attn_sparsity: Attention sparsity ratio (1.0 = dense).
        compress_weight: Enable 4-bit weight compression.
        compress_cache: Enable 4-bit KV cache compression.
        num_bits: Quantization bit-width for compression.
        group_size: Group size for group-wise quantization.

    Returns:
        A frozen Policy dataclass instance.
    """
    weight_config = create_compression_config(
        num_bits=num_bits, group_size=group_size, group_dim=0, symmetric=False
    )
    cache_config = create_compression_config(
        num_bits=num_bits, group_size=group_size, group_dim=2, symmetric=False
    )

    policy = Policy(
        gpu_batch_size=gpu_batch_size,
        num_gpu_batches=num_gpu_batches,
        w_gpu_percent=w_gpu_percent,
        w_cpu_percent=w_cpu_percent,
        cache_gpu_percent=cache_gpu_percent,
        cache_cpu_percent=cache_cpu_percent,
        act_gpu_percent=act_gpu_percent,
        act_cpu_percent=act_cpu_percent,
        overlap=overlap,
        sep_layer=sep_layer,
        pin_weight=pin_weight,
        cpu_cache_compute=cpu_cache_compute,
        attn_sparsity=attn_sparsity,
        compress_weight=compress_weight,
        comp_weight_config=weight_config,
        compress_cache=compress_cache,
        comp_cache_config=cache_config,
    )

    logger.info(
        "Policy created: batch_size=%d, weights=%d%%GPU/%d%%CPU/%d%%disk, "
        "cache=%d%%GPU/%d%%CPU/%d%%disk, compress_weight=%s, compress_cache=%s",
        gpu_batch_size,
        w_gpu_percent,
        w_cpu_percent,
        policy.w_disk_percent,
        cache_gpu_percent,
        cache_cpu_percent,
        policy.cache_disk_percent,
        compress_weight,
        compress_cache,
    )
    return policy
