# SPDX-License-Identifier: Apache-2.0
"""NGQ2 checkpoints: n-gram lookup tables stored as a 2-bit trellis code.

Ported from vllm-project/vllm#66576 to run on stock vLLM. Only the table in
`modules_to_quantize` is packed; every other layer is unquantized.
"""

from typing import Any

import regex as re
import torch
from torch import nn
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLEEmbedding,
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLENvFp4EmbeddingMethod,
    Qwen4ExpPLEPinnedHostEmbedding,
)
from vllm.models.qwen4_exp.nvidia import ngram_embedding as _nv_ple
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

# PLE storage paths that do not go through this method's decode (names by vLLM
# version: 0.34 has only the disk one; 0.35 adds host staging and the peer pool).
_UNSUPPORTED_PLE_PATHS = tuple(
    getattr(_nv_ple, name)
    for name in (
        "Qwen4ExpPLEDiskOffloadEmbedding",
        "Qwen4ExpPLEHostStagedEmbedding",
        "Qwen4ExpPLEPoolEmbedding",
    )
    if hasattr(_nv_ple, name)
)

# The format parameters the decode kernel implements.
_SUPPORTED_CODE = {
    "version": 1,
    "code": "qtip_hyb_trellis",
    "L": 16,
    "K": 2,
    "V": 2,
    "granularity": "row",
}
# NGQ2 stores two values per 4-bit symbol, so four values per byte.
_NGQ2_VALUES_PER_BYTE = 4
_NGQ2_CODEBOOK_ENTRIES = 512


def _table_key(name: str) -> str:
    """Drop the wrapper prefix, which differs between HF and vLLM module names."""
    return name.rpartition("layers.")[2]


def _ngq2_shards_as_stock_planes(weights):
    """Rename NGQ2 shard planes to the `weight`/`weight_scale` shards the stock
    PLE loader reads; the 1-D row gain becomes a [rows, 1] column."""
    for name, tensor in weights:
        if ".shard_" in name and name.endswith(".ngq2_symbols"):
            name = name.removesuffix("ngq2_symbols") + "weight"
        elif ".shard_" in name and name.endswith(".ngq2_gain"):
            name = name.removesuffix("ngq2_gain") + "weight_scale"
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(1)
        yield name, tensor


class Ngq2Config(QuantizationConfig):
    """Config class for NGQ2 packed n-gram tables."""

    def __init__(self, modules_to_quantize: list[str]) -> None:
        super().__init__()
        self.modules_to_quantize = modules_to_quantize

    def get_name(self) -> str:
        return "ngq2"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Ngq2Config":
        if current_platform.is_rocm():
            raise NotImplementedError("NGQ2 PLE tables are not supported on ROCm")
        for key, value in _SUPPORTED_CODE.items():
            if config.get(key) != value:
                raise NotImplementedError(
                    f"NGQ2 {key}={config.get(key)!r} is not supported, "
                    f"expected {value!r}"
                )
        if "base_quantization_config" in config:
            raise NotImplementedError(
                "NGQ2 on a quantized backbone (base_quantization_config) is not "
                "supported"
            )
        modules_to_quantize = cls.get_from_keys(config, ["modules_to_quantize"])
        if len(modules_to_quantize) != 1:
            raise NotImplementedError(
                "NGQ2 supports exactly one table, got "
                f"modules_to_quantize={modules_to_quantize!r}"
            )
        return cls(modules_to_quantize)

    def get_checkpoint_weight_mapper(self) -> WeightsMapper:  # type: ignore[override]
        """Give the codebook to its table and the shard planes stock names."""
        (table,) = self.modules_to_quantize
        return super().get_checkpoint_weight_mapper() | WeightsMapper(
            orig_to_new_regex={
                re.compile(r"^ngq2\.codebook$"): f"{table}.ngq2_codebook"
            },
            weights_transforms=[_ngq2_shards_as_stock_planes],
        )

    def is_table_quantized(self, prefix: str) -> bool:
        """Return whether the n-gram table at `prefix` is stored as NGQ2."""
        return _table_key(prefix) in map(_table_key, self.modules_to_quantize)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        if isinstance(layer, RoutedExperts):
            return UnquantizedFusedMoEMethod(layer.moe_config)
        return None


class Qwen4ExpPLENgq2EmbeddingMethod(Qwen4ExpPLENvFp4EmbeddingMethod):
    """NGQ2 PLE embedding: 2-bit trellis symbols, one gain per row, one codebook.

    Subclasses the NVFP4 method only so the stock shard loader takes the
    `weight` (uint8 symbols) and `weight_scale` (bf16 gain) shards byte-exact;
    every NVFP4-specific step is overridden here. Rows stay packed in storage
    and a lookup decodes only the selected rows to the activation dtype.
    """

    def create_weights(
        self,
        layer: Qwen4ExpPLEEmbedding,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size, params_dtype
        # shortcut: host staging (disk offload; in 0.35 also CPU offload without UVA)
        # decodes NVFP4 rows only, and the Engram peer pool returns raw rows. Refuse
        # them instead of serving NGQ2 bytes through the wrong decoder.
        if isinstance(layer, _UNSUPPORTED_PLE_PATHS):
            raise NotImplementedError(
                f"NGQ2 PLE tables do not support {type(layer).__name__} "
                "(disk offload, host staging without UVA, or the Engram peer pool)"
            )
        if input_size_per_partition % _NGQ2_VALUES_PER_BYTE:
            raise ValueError(
                "NGQ2 PLE embedding dimension must be divisible by "
                f"{_NGQ2_VALUES_PER_BYTE}, got {input_size_per_partition}"
            )
        weight_loader = extra_weight_attrs.get("weight_loader")
        num_rows = sum(output_partition_sizes)
        for name, width, dtype in (
            ("weight", input_size_per_partition // _NGQ2_VALUES_PER_BYTE, torch.uint8),
            ("weight_scale", 1, torch.bfloat16),
        ):
            parameter = ModelWeightParameter(
                data=layer.allocate_embedding_weight(num_rows, width, dtype),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            layer.register_parameter(name, parameter)
        codebook = nn.Parameter(
            torch.full(
                (_NGQ2_CODEBOOK_ENTRIES, 2),
                torch.finfo(torch.float32).min,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("ngq2_codebook", codebook)
        if layer.weight_scale.is_pinned():
            self._uva_weight_scale = get_accelerator_view_from_cpu_tensor(
                layer.weight_scale
            )

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Reject NGQ2 PLE checkpoints without a codebook."""
        if torch.any(layer.ngq2_codebook == torch.finfo(torch.float32).min):
            raise ValueError("NGQ2 PLE checkpoint is missing its codebook")
        # Skip the NVFP4 global-scale check: NGQ2 has no weight_scale_2.
        Qwen4ExpPLEEmbeddingMethod.process_weights_after_loading(self, layer)

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        ids = input_.reshape(-1)
        output = torch.empty(
            (*input_.shape, layer.embedding_dim),
            dtype=layer.params_dtype,
            device=input_.device,
        )
        # Device rows are already local, so every ID in range is owned.
        self.decode_rows(
            layer.weight,
            layer.weight_scale,
            layer.ngq2_codebook,
            ids,
            output,
            0,
            layer.weight.shape[0],
        )
        return output

    @staticmethod
    def decode_rows(
        symbols: torch.Tensor,
        gain: torch.Tensor,
        codebook: torch.Tensor,
        ids: torch.Tensor,
        output: torch.Tensor,
        vocab_start: int,
        vocab_end: int,
    ) -> None:
        """Decode the rows of `ids` in `[vocab_start, vocab_end)` into `output`."""
        if ids.numel():
            _lookup_ngq2_ple_embedding_kernel[(ids.numel(),)](
                symbols,
                gain,
                codebook,
                ids,
                output,
                output.shape[-1],
                vocab_start,
                vocab_end,
                BLOCK_T=triton.next_power_of_2(output.shape[-1] // 2),
            )

    def lookup_from_pinned(
        self,
        layer: Qwen4ExpPLEPinnedHostEmbedding,
        ids: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        self.decode_rows(
            layer._uva_weight,
            self._uva_weight_scale,
            layer.ngq2_codebook,
            ids,
            output,
            layer.shard_indices.org_vocab_start_index,
            layer.shard_indices.org_vocab_end_index,
        )


@triton.jit
def _ngq2_symbol(symbols_ptr, step, mask):
    """Read a 4-bit symbol: the even step is the high nibble of its byte."""
    byte = tl.load(symbols_ptr + step // 2, mask=mask, other=0).to(tl.uint32)
    return (byte >> ((1 - step % 2) * 4)) & 0xF


@triton.jit
def _lookup_ngq2_ple_embedding_kernel(
    symbols_ptr,
    gain_ptr,
    codebook_ptr,
    ids_ptr,
    output_ptr,
    embedding_dim,
    vocab_start,
    vocab_end,
    BLOCK_T: tl.constexpr,
):
    """Decode owned NGQ2 PLE rows; write zeros for rows another rank owns."""
    row = tl.program_id(0).to(tl.int64)
    idx = tl.load(ids_ptr + row).to(tl.int64)
    owned = (idx >= vocab_start) & (idx < vocab_end)
    local_idx = tl.where(owned, idx - vocab_start, 0)
    num_steps = embedding_dim // 2
    steps = tl.arange(0, BLOCK_T)
    in_row = steps < num_steps
    mask = owned & in_row
    row_ptr = symbols_ptr + local_idx * (num_steps // 2)
    # Tail-biting trellis: a step's state is its symbol and the three before it.
    state = (
        (_ngq2_symbol(row_ptr, (steps + num_steps - 3) % num_steps, mask) << 12)
        | (_ngq2_symbol(row_ptr, (steps + num_steps - 2) % num_steps, mask) << 8)
        | (_ngq2_symbol(row_ptr, (steps + num_steps - 1) % num_steps, mask) << 4)
        | _ngq2_symbol(row_ptr, steps, mask)
    )
    mixed = (state + 1) * state
    sign = tl.where(((mixed >> 15) & 1) == 1, -1.0, 1.0)
    entry = ((mixed >> 6) & 511).to(tl.int64)
    gain = tl.load(gain_ptr + local_idx, mask=owned, other=0).to(tl.float32)
    first = tl.load(codebook_ptr + entry * 2, mask=mask, other=0.0) * sign * gain
    second = tl.load(codebook_ptr + entry * 2 + 1, mask=mask, other=0.0) * gain
    row_output = output_ptr + row * embedding_dim
    tl.store(row_output + steps * 2, first.to(tl.bfloat16), mask=in_row)
    tl.store(row_output + steps * 2 + 1, second.to(tl.bfloat16), mask=in_row)
