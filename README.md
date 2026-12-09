# vllm-ngq2

A vLLM plugin that serves NGQ2 checkpoints with stock vLLM, with no change to
vLLM's source. NGQ2 stores the Qwen4Exp PLE n-gram table as a 2-bit trellis
code: `ngq2_symbols` (uint8, 4 values per byte), one bf16 gain per row
(`ngq2_gain`) and one shared 512-entry codebook (`ngq2.codebook`). Every other
weight stays BF16. Rows stay packed in memory; a Triton kernel decodes only the
rows a step looks up, from GPU memory or from pinned host memory.

For dnotitia/Qwen3.8-Flash-Next-NGQ2 the PLE table is about 13.4 GB instead of
about 102 GB in BF16 (320,001,536 rows x 160 values).

## Install and use

```bash
pip install vllm-ngq2
vllm serve dnotitia/Qwen3.8-Flash-Next-NGQ2 --tensor-parallel-size N
```

No flag is needed. vLLM loads the plugin through the `vllm.general_plugins`
entry point, and the checkpoint's `quantization_config.quant_method: "ngq2"`
selects it. vLLM keeps Qwen4Exp PLE tables in pinned host memory by default
(`engram_config.cpu_offload` defaults to true); the packed NGQ2 table stays
packed there. To keep it on the GPU instead, add
`--engram-config '{"cpu_offload": false}'`.

## Supported vLLM versions

| vLLM | Status |
|---|---|
| 0.34.0, 0.35.0 | tested: unit tests, real checkpoint rows, tiny end-to-end serving |
| 0.33.x | not supported: no `WeightsMapper.weights_transforms` |
| 0.32.x and older | not supported: no Qwen4Exp NVFP4 PLE method |
| 0.36 and newer | excluded by the `vllm<0.36` pin until re-tested |

The plugin patches one private vLLM function (see
[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)), so the pin follows vLLM minor
releases. If that function changes, `register()` fails at startup with a clear
error instead of loading the table in a wrong format.

## Limitations

- CUDA only. ROCm is refused when the quantization config is parsed.
- No disk offload (`engram_config.disk_offload`), no Engram peer pool
  (`peer_group_size`), and no CPU offload on a system without UVA (vLLM 0.35
  stages those rows on the host and decodes them as NVFP4). These paths raise
  `NotImplementedError` at load time.
- Exactly one NGQ2 table per checkpoint, on an unquantized backbone
  (no `base_quantization_config`).
- Format fixed to version 1, `qtip_hyb_trellis`, L=16, K=2, V=2, one gain per row.

## Tests

```bash
pip install -e . pytest
pytest tests                       # ported NGQ2 tests + plugin wiring
NGQ2_HF_DIR=<dir with the table's .safetensors> NGQ2_REF_DIR=<dir with ngq.py> \
  pytest tests/test_real_table.py  # real rows, bit-exact vs the reference decoder
python tests/e2e_tiny.py <workdir> # tiny model served by LLM(): NGQ2 == BF16
```

## Credits

- Paper: Donghoon Han, Minseop Jung, Dong Woo Kwak, SeungJae Lee, Junhoo Lee.
  [N-Gram Memories at Two Bits: Quantizing Lookup Tables in Large Language
  Models](https://arxiv.org/abs/2610.21810) (arXiv:2610.21810).
- The code is ported from the in-tree pull request
  [vllm-project/vllm#66576](https://github.com/vllm-project/vllm/pull/66576)
  by Donghoon Han, Minseop Jung, Dongwoo Kwak and Junhoo Lee. Once that lands
  in a vLLM release, use that release and drop this plugin.

## License

Apache-2.0
