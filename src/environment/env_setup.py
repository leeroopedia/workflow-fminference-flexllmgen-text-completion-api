"""
Execution environment initialization and teardown.

FlexLLMGen uses a three-tier memory hierarchy (GPU, CPU, disk) managed
through an ExecutionEnv object. This module wraps the creation and
cleanup of that environment.
"""

import logging
import os
from pathlib import Path

from flexllmgen.flex_opt import ExecutionEnv

logger = logging.getLogger(__name__)


def create_execution_env(offload_dir: str = "~/flexllmgen_offload_dir") -> ExecutionEnv:
    """Create a FlexLLMGen execution environment.

    Sets up GPU, CPU, and disk device handles along with background copy
    threads used for overlapped I/O during inference.

    Args:
        offload_dir: Path to a directory for disk-tier tensor storage.
            An NVMe SSD is recommended for best performance.

    Returns:
        An ExecutionEnv instance with .gpu, .cpu, .disk, and .mixed handles.

    Raises:
        FileNotFoundError: If the offload directory does not exist.
    """
    expanded = os.path.expanduser(offload_dir)
    if not os.path.isdir(expanded):
        logger.info("Creating offload directory: %s", expanded)
        Path(expanded).mkdir(parents=True, exist_ok=True)

    logger.info("Creating execution environment (offload_dir=%s)", expanded)
    env = ExecutionEnv.create(expanded)
    logger.info("Execution environment ready")
    return env


def shutdown_env(env: ExecutionEnv) -> None:
    """Shut down the execution environment and release resources.

    Closes background copy threads used for disk offloading. Always call
    this when generation is complete to avoid dangling threads.

    Args:
        env: The ExecutionEnv to shut down.
    """
    logger.info("Shutting down execution environment")
    env.close_copy_threads()
    logger.info("Execution environment shut down")
