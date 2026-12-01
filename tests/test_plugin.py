# SPDX-License-Identifier: Apache-2.0
"""Plugin wiring: entry point, idempotent register(), the one patch."""

from importlib.metadata import entry_points

import pytest
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLEFp8EmbeddingMethod,
    Qwen4ExpPLENvFp4EmbeddingMethod,
    Qwen4ExpPLEUnquantizedEmbeddingMethod,
)

import vllm_ngq2
from vllm_ngq2.ngq2 import Ngq2Config, Qwen4ExpPLENgq2EmbeddingMethod

from .test_ple_ngq2 import _NGQ2_CONFIG, _NGQ2_TABLE


def test_entry_point_is_discovered():
    (ep,) = [e for e in entry_points(group="vllm.general_plugins") if e.name == "ngq2"]
    assert ep.value == "vllm_ngq2:register"
    assert ep.load() is vllm_ngq2.register


def test_vllm_loads_the_plugin():
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    assert get_quantization_config("ngq2") is Ngq2Config


def test_register_is_idempotent():
    patched = Qwen4ExpPLEEmbeddingMethod.from_quant_config
    vllm_ngq2.register()
    vllm_ngq2.register()
    assert Qwen4ExpPLEEmbeddingMethod.from_quant_config is patched
    assert get_quantization_config("ngq2") is Ngq2Config


def test_from_quant_config_routes_ngq2_and_defers_otherwise():
    select = Qwen4ExpPLEEmbeddingMethod.from_quant_config
    config = Ngq2Config.from_config(_NGQ2_CONFIG)
    assert type(select(config, _NGQ2_TABLE)) is Qwen4ExpPLENgq2EmbeddingMethod
    assert type(select(None, _NGQ2_TABLE)) is Qwen4ExpPLEUnquantizedEmbeddingMethod
    assert type(select(None, "t", "nvfp4")) is Qwen4ExpPLENvFp4EmbeddingMethod
    assert type(select(None, "t", "float8_e4m3fn")) is Qwen4ExpPLEFp8EmbeddingMethod
    with pytest.raises(ValueError, match="ple_embedding_dtype"):
        select(None, "t", "int4")


def test_register_refuses_a_changed_target(monkeypatch):
    monkeypatch.setattr(
        Qwen4ExpPLEEmbeddingMethod,
        "from_quant_config",
        staticmethod(lambda quant_config, prefix: None),
    )
    with pytest.raises(RuntimeError, match="from_quant_config"):
        vllm_ngq2.register()


def test_rocm_is_refused(monkeypatch):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    with pytest.raises(NotImplementedError, match="ROCm"):
        Ngq2Config.from_config(_NGQ2_CONFIG)
