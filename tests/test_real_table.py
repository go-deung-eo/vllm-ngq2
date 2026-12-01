# SPDX-License-Identifier: Apache-2.0
"""Real checkpoint rows: HF NGQ2 tensors -> stock loader path -> plugin decode.

Loads a few shards of dnotitia/Qwen3.8-Flash-Next-NGQ2's PLE table through the
model's weight mapper (plugin transforms included) and the stock shard loader
into the full-size table, then compares every row of those shards bit-exactly
with the release reference decoder (`ngq.py`), on the device and pinned paths.

Needs (skipped otherwise):
  NGQ2_HF_DIR  folder with the HF safetensors files that hold the table
  NGQ2_REF_DIR folder with the release `ngq.py`
Memory: ~13 GiB GPU (device) or ~13 GiB pinned host (pinned) for the table.
"""

import glob
import os
import sys

import pytest
import torch
from safetensors import safe_open
from transformers import Qwen4ExpTextConfig
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.engram import EngramConfig
from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration
from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpNGramEmbedding

from vllm_ngq2.ngq2 import Ngq2Config, Qwen4ExpPLENgq2EmbeddingMethod

from .test_ple_ngq2 import _NGQ2_CONFIG, _NGQ2_TABLE

HF_DIR = os.environ.get("NGQ2_HF_DIR", "")
REF_DIR = os.environ.get("NGQ2_REF_DIR", "")
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and HF_DIR and REF_DIR),
    reason="needs CUDA, NGQ2_HF_DIR and NGQ2_REF_DIR",
)
# Checkpoint shards to check; the last one is the short tail shard if present.
SHARDS = (0, 1, 10, 127)


def _checkpoint_tensors():
    """Yield the chosen shards' HF tensors and the codebook, as the loader would."""
    wanted = {"ngq2.codebook"} | {
        f"{_NGQ2_TABLE}.shard_{i}.ngq2_{p}" for i in SHARDS for p in ("symbols", "gain")
    }
    found = set()
    for path in sorted(glob.glob(f"{HF_DIR}/*.safetensors")):
        with safe_open(path, "pt") as f:
            for name in wanted & set(f.keys()):
                found.add(name)
                yield name, f.get_tensor(name)
    assert "ngq2.codebook" in found, "codebook not in NGQ2_HF_DIR"


@pytest.mark.parametrize("pinned", [False, True])
def test_real_rows_match_the_reference(dist_init, pinned):
    sys.path.insert(0, REF_DIR)
    import ngq

    config = Qwen4ExpTextConfig(
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=20_000_000,
        make_ngram_vocab_size_divisible_by=128,
        split_ngram_parts=128,
        ple_embed_dim=2560,
        eos_token_id=0,
    )
    quant_config = Ngq2Config.from_config(_NGQ2_CONFIG)
    vllm_config = VllmConfig()
    vllm_config.engram_config = EngramConfig(cpu_offload=pinned)
    with set_current_vllm_config(vllm_config), torch.device("cuda"):
        module = Qwen4ExpNGramEmbedding(
            config,
            2560,
            0,
            8,
            data_parallel_rank=0,
            prefix="language_model.model.layers.1.ple.ple_embedding",
            quant_config=quant_config,
            params_dtype=torch.bfloat16,
        )
    layer = module.ngram_embedding
    assert isinstance(layer.embedding_method, Qwen4ExpPLENgq2EmbeddingMethod)
    shard_rows = -(-layer.org_vocab_size // 128)
    assert shard_rows == 2_500_012

    # The model's own mapper plus the plugin's, as AutoWeightsLoader combines them.
    mapper = (
        Qwen4ExpForConditionalGeneration.hf_to_vllm_mapper
        | quant_config.get_checkpoint_weight_mapper()
    )
    head = "language_model.model.layers.1.ple.ple_embedding."
    raw = {}
    stream = []
    for name, tensor in mapper.apply(_checkpoint_tensors()):
        assert name.startswith(head), name
        stream.append((name.removeprefix(head), tensor))
    loaded = module.load_weights(iter(stream))
    layer.embedding_method.process_weights_after_loading(layer)
    assert loaded == {
        "ngram_embedding.weight",
        "ngram_embedding.weight_scale",
        "ngram_embedding.ngq2_codebook",
    }
    for name, tensor in _checkpoint_tensors():
        raw[name] = tensor

    lookup = layer._lookup if pinned else layer
    batch = 1 << 18
    checked = 0
    for shard in SHARDS:
        key = f"{_NGQ2_TABLE}.shard_{shard}.ngq2_"
        if key + "symbols" not in raw:
            continue
        sym, gain = raw[key + "symbols"], raw[key + "gain"]
        reference = ngq.PackedTable(
            "qtip-row",
            sym.shape[0],
            160,
            ngq._GPUStore(sym, gain, "cuda"),
            raw["ngq2.codebook"],
            device="cuda",
        )
        local = torch.randperm(sym.shape[0], device="cuda")
        for start in range(0, local.numel(), batch):
            ids = local[start : start + batch]
            got = lookup((ids + shard * shard_rows)[:, None])[:, 0]
            want = reference.decode_rows(ids)
            assert want.float().abs().sum() > 0
            mismatched = (got.view(torch.int16) != want.view(torch.int16)).any(1)
            assert not mismatched.any(), f"shard {shard}: {int(mismatched.sum())} rows"
        checked += sym.shape[0]
        del reference
    print(f"pinned={pinned}: {checked} rows bit-exact vs ngq.py")
    assert checked >= 3 * shard_rows
