# SPDX-License-Identifier: Apache-2.0
import contextlib
import os
import tempfile

import pytest

import vllm_ngq2

# vLLM calls register() in each process; the tests do it once here.
vllm_ngq2.register()


@pytest.fixture
def dist_init():
    """A one-rank process group, as vLLM's own tests/conftest.py builds it."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import cleanup_dist_env_and_memory
    from vllm.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.platforms import current_platform

    fd, temp_file = tempfile.mkstemp()
    os.close(fd)
    try:
        with set_current_vllm_config(VllmConfig()):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{temp_file}",
                local_rank=0,
                backend=current_platform.dist_backend,
            )
            initialize_model_parallel(1, 1)
            yield
        cleanup_dist_env_and_memory()
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temp_file)
