# How the plugin works

The in-tree version (vllm-project/vllm#66576) edits four vLLM files. The plugin
gets the same behaviour from outside, with one monkeypatch.

## 1. Entry point

`pyproject.toml` declares

```toml
[project.entry-points."vllm.general_plugins"]
ngq2 = "vllm_ngq2:register"
```

vLLM calls every `vllm.general_plugins` entry point in each process it starts
(API server, engine core, every worker), before it builds the model. So
`register()` runs many times per server and must be idempotent.

## 2. `register()`

1. Imports vLLM's Qwen4Exp PLE classes and the plugin's `ngq2.py`. If they are
   missing (a vLLM without the Qwen4Exp NVFP4 PLE code), it raises a
   `RuntimeError` naming the installed vLLM version.
2. Registers the quantization config (step 3).
3. Applies the one monkeypatch (step 5), unless it is already applied.

## 3. Quantization config registration

`register_quantization_config("ngq2")(Ngq2Config)` is vLLM's public hook for
out-of-tree methods. It adds `ngq2` to the known methods and to the platform's
supported list, so a checkpoint with `quant_method: "ngq2"` resolves to
`Ngq2Config`. Re-registering the same class is harmless, which keeps
`register()` idempotent.

`Ngq2Config.from_config` checks the format parameters the kernel implements
(version 1, `qtip_hyb_trellis`, L16 K2 V2, row gains), exactly one table and no
quantized backbone, and refuses ROCm. `get_quant_method` returns the
unquantized methods for linear and MoE layers: the backbone is BF16.

## 4. Weight mapper and transforms

The model loader (`AutoWeightsLoader.load_weights`) merges
`quant_config.get_checkpoint_weight_mapper()` into its mapper and applies it to
the raw checkpoint stream. `Ngq2Config` returns:

- a regex rename `^ngq2\.codebook$` -> `<table>.ngq2_codebook`, so the
  top-level codebook reaches the table module and loads as a plain parameter;
- a `weights_transforms` entry that renames each shard plane to the name the
  stock PLE shard loader already understands:
  - `...ngram_embedding.shard_<i>.ngq2_symbols` -> `...shard_<i>.weight` (uint8)
  - `...ngram_embedding.shard_<i>.ngq2_gain` -> `...shard_<i>.weight_scale`,
    and the 1-D gain becomes a `[rows, 1]` column.

The stock loader (`Qwen4ExpNGramEmbedding.load_weights`) reads the shard
suffixes `("weight", "weight_scale")` only when the table's method is an
instance of `Qwen4ExpPLENvFp4EmbeddingMethod`. It then checks the shape and that
the dtype matches the parameter exactly (no cast), and copies each shard's rows
into place. That is why the NGQ2 method subclasses the NVFP4 one.

## 5. The NGQ2 method and the one monkeypatch

`Qwen4ExpPLENgq2EmbeddingMethod(Qwen4ExpPLENvFp4EmbeddingMethod)` overrides
every NVFP4-specific step:

| Step | NGQ2 behaviour |
|---|---|
| `create_weights` | `weight` uint8 `[rows, dim/4]`, `weight_scale` bf16 `[rows, 1]` (the gain), `ngq2_codebook` f32 `[512, 2]`; no `weight_scale_2`. Raises for a disk-offload table. |
| `process_weights_after_loading` | fails if the codebook never loaded; skips the NVFP4 global-scale check |
| `embedding`, `decode_rows`, `lookup_from_pinned` | the NGQ2 Triton decode kernel, on device or from the pinned table through a UVA view |
| `lookup_dtype`, `dequantize` | inherited: rows come out already in the activation dtype |

vLLM picks a table's method in one place,
`Qwen4ExpPLEEmbeddingMethod.from_quant_config(quant_config, prefix,
embedding_dtype)`, called by the NVIDIA and AMD PLE layers. The plugin replaces
that staticmethod with a wrapper: for an `Ngq2Config` (and no
`ple_embedding_dtype` override) it returns the NGQ2 method for the configured
table and the unquantized method for any other table; everything else goes to
the original function unchanged. This is the only patch.

Other places in vLLM that test `isinstance(method,
Qwen4ExpPLENvFp4EmbeddingMethod)` and what happens for NGQ2:

| Place | Result |
|---|---|
| `nvidia/ngram_embedding.py` shard loader | wanted: loads `weight` and `weight_scale` shards, exact dtype |
| `nvidia/ngram_embedding.py` rejection of an unsharded `ngram_embedding.weight` | wanted: NGQ2 tables are always sharded |
| `Qwen4ExpPLEDiskOffloadEmbedding` (would decode staged rows as NVFP4) | never reached: `create_weights` raises `NotImplementedError` first |
| `amd/ple_layer.py` (rejects NVFP4 on ROCm) | never reached: `Ngq2Config.from_config` refuses ROCm first |

## 6. What breaks if vLLM changes

- `from_quant_config` renamed, no longer a staticmethod, or its parameters
  changed: `register()` raises a `RuntimeError` at startup. It never falls back
  to loading the table as BF16.
- The stock shard loader stops keying on the NVFP4 class or renames
  `weight_scale`: the shards fall through to the generic loader, which fails
  on an unknown `shard_<i>` name, or the stock shape/dtype check fails.
- `WeightsMapper.weights_transforms` removed (it is absent in 0.33): building
  the mapper raises `TypeError`.
- New `isinstance(..., Qwen4ExpPLENvFp4EmbeddingMethod)` branches: the NGQ2
  method would take the NVFP4 path there. This is the main reason for the
  `vllm<0.36` pin: each new minor release needs a grep for that class and a
  test run. (0.35 added two: host staging without UVA and the Engram peer
  pool; the plugin refuses both at load time.)

When #66576 (or an equivalent) is in a vLLM release, that release supports
NGQ2 natively and this plugin should not be installed with it.
