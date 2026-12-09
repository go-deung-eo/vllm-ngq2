# SPDX-License-Identifier: Apache-2.0
"""End-to-end: a tiny random Qwen4Exp served by stock vLLM `LLM()` + this plugin.

Builds two checkpoints from one random model: an NGQ2 one (random packed table)
and a BF16 one whose table holds the same rows decoded by an independent torch
reference. Greedy tokens and logprobs must be identical. A third NGQ2 run with
a different codebook must differ, which shows the table reaches the output.

    python tests/e2e_tiny.py WORKDIR   # WORKDIR outside any synced folder
"""

import json
import subprocess
import sys
from pathlib import Path

PROMPTS = [[1000, 2000, 3000, 4000, 5000], [7, 7, 7, 7], [42, 4242, 424, 24]]
TABLE = "model.layers.1.ple.ple_embedding.ngram_embedding"
NGQ2_CONFIG = {
    "quant_method": "ngq2",
    "version": 1,
    "bits": 2,
    "code": "qtip_hyb_trellis",
    "L": 16,
    "K": 2,
    "V": 2,
    "codebook": {"tensor": "ngq2.codebook", "type": "hyb", "base_entries": 512},
    "gain": "ncc_bf16",
    "granularity": "row",
    "modules_to_quantize": [TABLE],
    "packed_tensor_suffixes": {"symbols": "ngq2_symbols", "row_gain": "ngq2_gain"},
    "checkpoint_parts": "shard_{j}",
}
TINY = dict(
    hidden_size=256,
    num_hidden_layers=4,
    layer_types=["linear_attention"] * 3 + ["full_attention"],
    num_attention_heads=4,
    num_key_value_heads=1,
    head_dim=64,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=32,
    linear_value_head_dim=32,
    num_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=128,
    shared_expert_intermediate_size=128,
    ngram_vocab_size_base=1000,
    split_ngram_parts=4,
    hc_lowrank=28,  # 28 + hc_count 4 = 32: no padding shard, which the
    # unquantized (BF16) load of vLLM 0.34 reports as an unloaded weight
    indexer_n_heads=2,
    indexer_head_dim=32,
    mtp_num_hidden_layers=0,
)


def decode_reference(symbols, gain, codebook):
    """Vectorized NGQ2 row decode, written from the format, not the kernel."""
    import torch

    nib = torch.stack((symbols >> 4, symbols & 15), -1).flatten(-2).long()  # [R, T]
    # Tail-biting: step t's state is the nibbles t-3, t-2, t-1, t (mod T).
    state = sum(torch.roll(nib, back, 1) << (4 * back) for back in (3, 2, 1, 0))
    mixed = (state + 1) * state
    pair = codebook[(mixed >> 6) & 511]  # [R, T, 2]
    sign = 1 - 2 * ((mixed >> 15) & 1).float()
    pair = torch.stack((pair[..., 0] * sign, pair[..., 1]), -1).flatten(-2)
    return (pair * gain.float()[:, None]).to(torch.bfloat16)


def build(workdir: Path, base_config: dict) -> None:
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen4ExpForCausalLM, Qwen4ExpTextConfig
    from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpNGramEmbedding

    text = {k: v for k, v in base_config["text_config"].items() if k != "mtp"}
    text.update(TINY)
    # head_dim 64 x partial_rotary_factor 0.25 = 16 rotary dims: the M-RoPE sections must sum to 8
    # (vLLM 0.35 asserts it; the real model has 256 x 0.25 -> [11, 11, 10])
    text["rope_parameters"] = dict(text["rope_parameters"], mrope_section=[3, 3, 2])
    torch.manual_seed(0)
    config = Qwen4ExpTextConfig(**text)
    config.architectures = ["Qwen4ExpForCausalLM"]
    state = Qwen4ExpForCausalLM(config).to(torch.bfloat16).state_dict()
    del state[f"{TABLE}.weight"]

    _, _, total = Qwen4ExpNGramEmbedding._make_vocab_layout(
        ngram_vocab_size_base=config.ngram_vocab_size_base,
        ngram_heads=(config.ngram_size - 1) * config.heads_per_ngram,
        ple_dense_layer_id=0,
    )
    divisor = config.make_ngram_vocab_size_divisible_by
    rows = -(-total // divisor) * divisor  # the table vLLM allocates
    parts = config.split_ngram_parts
    shard = -(-rows // parts)
    head_dim = config.ple_embed_dim // ((config.ngram_size - 1) * config.heads_per_ngram)
    g = torch.Generator().manual_seed(1)
    symbols = torch.randint(0, 256, (rows, head_dim // 4), generator=g, dtype=torch.uint8)
    gain = (torch.rand(rows, generator=g) + 0.5).to(torch.bfloat16)
    codebooks = {
        "ngq2": torch.randn(512, 2, generator=g),
        "ngq2_other": torch.randn(512, 2, generator=g),
    }
    decoded = decode_reference(symbols, gain, codebooks["ngq2"])

    def write(name, tensors, quant=None):
        out = workdir / name
        out.mkdir(parents=True, exist_ok=True)
        cfg = config.to_dict()
        if quant:
            cfg["quantization_config"] = quant
        (out / "config.json").write_text(json.dumps(cfg))
        save_file({**state, **tensors}, out / "model.safetensors")

    def shards(suffix, tensor):
        return {
            f"{TABLE}.shard_{i}.{suffix}": tensor[i * shard : (i + 1) * shard].clone()
            for i in range(parts)
        }

    write("bf16", shards("weight", decoded))
    for name, codebook in codebooks.items():
        packed = shards("ngq2_symbols", symbols) | shards("ngq2_gain", gain)
        write(name, packed | {"ngq2.codebook": codebook}, NGQ2_CONFIG)


def serve(model: str, cpu_offload: bool) -> None:
    """Child process: greedy-generate and print tokens + logprobs as JSON."""
    from vllm import LLM, SamplingParams, TokensPrompt

    llm = LLM(
        model,
        skip_tokenizer_init=True,
        max_model_len=128,
        gpu_memory_utilization=0.25,
        engram_config={"cpu_offload": cpu_offload},
        seed=0,
    )
    params = SamplingParams(temperature=0, max_tokens=12, logprobs=1, detokenize=False)
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in PROMPTS], params)
    result = [
        (o.outputs[0].token_ids, [lp[t].logprob for lp, t in zip(o.outputs[0].logprobs, o.outputs[0].token_ids)])
        for o in outs
    ]
    print("RESULT " + json.dumps(result), flush=True)


def run(model: Path, cpu_offload: bool = False):
    proc = subprocess.run(
        [sys.executable, __file__, "--serve", str(model), str(int(cpu_offload))],
        capture_output=True,
        text=True,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    if proc.returncode or not lines:
        sys.stderr.write(proc.stderr[-6000:])
        raise SystemExit(f"serving {model.name} failed")
    return json.loads(lines[-1][len("RESULT "):])


if __name__ == "__main__":
    if sys.argv[1] == "--serve":
        serve(sys.argv[2], bool(int(sys.argv[3])))
        raise SystemExit
    workdir = Path(sys.argv[1])
    base = json.loads((Path(__file__).parent / "data" / "base_config.json").read_text())
    build(workdir, base)
    bf16 = run(workdir / "bf16")
    ngq2 = run(workdir / "ngq2")
    ngq2_pinned = run(workdir / "ngq2", cpu_offload=True)
    other = run(workdir / "ngq2_other")
    print("bf16       ", bf16)
    print("ngq2       ", ngq2)
    print("ngq2 pinned", ngq2_pinned)
    print("ngq2 other ", other)
    assert ngq2 == bf16, "NGQ2 and its decoded BF16 table must serve identically"
    assert ngq2_pinned == bf16, "pinned-host NGQ2 must serve identically"
    assert other != bf16, "a different codebook must change the output"
    print("E2E OK")
