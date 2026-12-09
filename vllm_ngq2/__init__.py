# SPDX-License-Identifier: Apache-2.0
"""vLLM plugin for NGQ2 Qwen4Exp PLE tables (loaded via `vllm.general_plugins`)."""

import inspect

# The patched stock selector's parameters; a change means this plugin is stale.
_EXPECTED_PARAMETERS = ["quant_config", "prefix", "embedding_dtype"]


def register() -> None:
    """Register the `ngq2` quant method and route its table to the NGQ2 method.

    vLLM calls this in every process, so it must be idempotent.
    """
    import vllm
    from vllm.model_executor.layers.quantization import register_quantization_config

    try:
        from vllm.models.qwen4_exp.common.ngram_embedding import (
            Qwen4ExpPLEEmbeddingMethod,
            Qwen4ExpPLEUnquantizedEmbeddingMethod,
        )

        from .ngq2 import Ngq2Config, Qwen4ExpPLENgq2EmbeddingMethod
    except ImportError as exc:
        raise RuntimeError(
            "vllm-ngq2 needs the Qwen4Exp NVFP4 PLE code of vLLM 0.34 or 0.35; "
            f"vLLM {vllm.__version__} does not have it: {exc}"
        ) from exc

    register_quantization_config("ngq2")(Ngq2Config)

    current = Qwen4ExpPLEEmbeddingMethod.__dict__.get("from_quant_config")
    original = getattr(current, "__func__", None)
    if getattr(original, "_ngq2_patched", False):
        return
    if (
        not isinstance(current, staticmethod)
        or list(inspect.signature(original).parameters) != _EXPECTED_PARAMETERS
    ):
        raise RuntimeError(
            "vllm-ngq2 cannot patch Qwen4ExpPLEEmbeddingMethod.from_quant_config "
            f"in vLLM {vllm.__version__}: expected a staticmethod with parameters "
            f"{_EXPECTED_PARAMETERS}, got {current!r}. Refusing to load NGQ2 "
            "checkpoints rather than fall back to a wrong table format."
        )

    def from_quant_config(quant_config, prefix, embedding_dtype=None):
        if isinstance(quant_config, Ngq2Config) and embedding_dtype is None:
            if quant_config.is_table_quantized(prefix):
                return Qwen4ExpPLENgq2EmbeddingMethod()
            return Qwen4ExpPLEUnquantizedEmbeddingMethod()
        return original(quant_config, prefix, embedding_dtype)

    from_quant_config._ngq2_patched = True
    from_quant_config.__wrapped__ = original
    Qwen4ExpPLEEmbeddingMethod.from_quant_config = staticmethod(from_quant_config)
