# Hybrid-Attention LLM Memory & Quantization Benchmarks

Reproducible, paired multi-seed evaluation of **hybrid linear-attention LLMs** (**Qwen3.5-4B** 3:1 Gated DeltaNet + attention and **IBM Granite 4.0-h-micro** Mamba-2 + attention) vs. dense Transformer baselines across weight quantization (NF4, AWQ, FP8, GGUF), KV-cache quantization (`fp8`, `int8`, `int4`), recurrent-state precision, long-context serving (up to 64k tokens in vLLM 0.36 on NVIDIA L40S), and local 4-core CPU inference.

License: **Apache-2.0** (no third-party vendor submodules or unlicensed datasets bundled; weights are loaded by Hugging Face ID at runtime).

---

## Key Findings

### 1. Hybrid + quantized serving unlocks 10×–28× KV capacity and 3×–4× 64k decode speed
Measured on NVIDIA L40S (48 GB, `vllm==0.36.0`, `gpu_memory_utilization=0.80`):

| Model & serving stack | Model load | KV capacity @20k | vs. dense Qwen3-4B | 64k prefill (tok/s) | 64k decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| `Qwen3-4B-Instruct-2507` bf16 (dense baseline) | 7.64 GiB | 192,256 | 1.00× | 6,970 | 36.3 |
| `Qwen3.5-4B` bf16 (hybrid 24 GDN + 8 attn) | 7.92 GiB | 780,340 | **4.06×** | 14,219 | 53.6 |
| `QuantTrio/Qwen3.5-4B-AWQ` + `fp8` KV + `bf16` state (lossless) | 4.93 GiB | 1,736,073 | **9.03×** | 19,267 (@16k) | **116.9 (@16k; 133.7 @1k)** |
| `cyankiwi/Qwen3.5-4B-AWQ-4bit` + `fp8` KV + `bf16` state | 3.21 GiB | 1,838,998 | **9.57×** (10.41× @64k) | 14,103 | **119.6 (3.29×)** |
| `Qwen3.5-4B` AWQ + `int4` KV + `bf16` state | 3.21 GiB | 3,349,410 | **17.42×** | — | — |
| `Granite-4.0-micro` bf16 (dense 40 attn) | — | 364,928 | 1.90× | 8,655 | 40.9 |
| `Granite-4.0-h-micro` FP8 + `fp8` KV + `bf16` state | ~3.2 GiB | **5,367,954** | **27.92×** (14.7× dense Granite) | **29,045** | **143.3 (3.95×)** |

### 2. AWQ quality is checkpoint-specific, not method-specific (paired 3-seed proof)
Evaluated across 3 paired seeds (**3,000 MMLU-Pro + 900 GSM8K** items per configuration, exact-item McNemar test; `max_new_tokens=1024` unless noted):

| Qwen3.5-4B variant | MMLU-Pro | GSM8K | IF (20) | Paired diff vs. hybrid bf16 |
|---|---:|---:|---:|---|
| `Qwen3-4B-Instruct-2507` bf16 (3 seeds, 1024 cap) | 0.4313 | 0.9267 | 0.95 | baseline |
| `Qwen3.5-4B` bf16 (3 seeds, 1024 cap) | 0.4453 | 0.9377 | 1.00 | +1.40% MMLU / +1.11% GSM8K vs. baseline |
| **`QuantTrio/Qwen3.5-4B-AWQ` + `fp8` KV (3 seeds, 1024 cap)** | **0.4457** | **0.9400** | **1.00** | **+0.03% (p=0.95) / +0.22% (p=0.75) — lossless** |
| `Hob-forge/Qwen3.5-4B-FP8` (seed 0, 1024 cap) | 0.4440 | 0.9400 | 1.00 | −0.40% / −1.00% (within gate) |
| `cyankiwi/Qwen3.5-4B-AWQ-4bit` (3 seeds HF 512 cap / s0 vLLM 1024 cap) | 0.4073 / 0.404 | 0.870 / 0.950 | 1.00 | **−3.97% (p<0.0001) / −4.4% — fails gate** |
| `axteam/Qwen3.5-4B-AWQ-4bit` (seed 0, 1024 cap) | 0.4210 | 0.9500 | 0.95 | **−2.7% — fails gate** |

> **Pitfall:** Single-seed testing made `cyankiwi` AWQ look near parity (`−0.2%` vs. baseline on seed 0), while 3 paired seeds exposed a highly significant `−3.97%` MMLU-Pro drop (`p < 0.0001`). Always verify quantization checkpoints across multiple paired seeds.
>
> **Why `QuantTrio` is lossless while `cyankiwi` drops ~4%:** Live vLLM memory profiling on L40S shows `QuantTrio` (`auto_awq`) loads at **4.93 GiB** (1,736,073 KV tokens, 116–134 tok/s decode) vs. `cyankiwi`'s **3.21 GiB** (1,838,998 KV tokens, 162–172 tok/s) — keeping ~1.7 GiB of sensitive layers at 16-bit trades ~25% decode speed for lossless accuracy.

### 3. Quantization safety does NOT transfer blindly across hybrid families
| Technique | Qwen3.5-4B (Gated DeltaNet) | Granite 4.0-h-micro (Mamba-2, NoPE) |
|---|---|---|
| **NF4 (bitsandbytes, GPU)** | **PASS** (MMLU +0.13%, GSM8K −1.33% at 512 cap; 0.9533 on seed 0 at 1024 cap) | **FAIL** (GSM8K −3.22% p=0.0036, IF −15% p=0.0027) |
| **FP8 weights (vLLM)** | **PASS** (−0.4% MMLU, −1.0% GSM8K) | **PASS** (paired vs. vLLM bf16: MMLU −0.50% p=0.26, GSM8K +1.11% p=0.22) |
| **`fp8` / `int8` KV cache** | **Accuracy-neutral** (±0.5% MMLU/GSM8K, IF 1.00) | MMLU/GSM8K neutral; drops 2 deterministic IF prompts (1.00 → 0.90) |
| **`int4_per_token_head` KV** | **Accuracy-neutral** (seed 0: +0.9% MMLU, −0.67% GSM8K) | **FAIL** (MMLU **−5.30%**, p<0.0001) |
| **n-gram speculative decode (natural prompts)** | **1.26×–2.41× faster** (1k → 16k) | **Slower** (218/156/130 vs. 359/211/257 tok/s) |
| **Long-context recall (4k/16k)** | 0.875 default / 1.00 at 4k, 0.875 at 16k with retrieval prompt | 0.667 default → **0.875** with retrieval-focused system prompt |

### 4. Practical serving & runtime gotchas (with measured evidence)
- **8-bit GDN recurrent state:** vLLM 0.36 rejects `--mamba-ssm-cache-dtype int8` for Qwen3.5 Gated DeltaNet (Mamba-2 only). In our custom HF cache probe ([`experiments/hf_quant_cache_bench.py`](experiments/hf_quant_cache_bench.py)), `int4` KV + `bf16` state cuts 4k cache **2.89×** with identical greedy outputs and NLL (`0.0082` vs. `0.0085`), whereas `int8` GDN state degrades continuation NLL ~7–8× (`0.0605–0.0653`), and adding an `int8` error-feedback buffer uses the exact same 25.2 MB as `bf16` state.
- **GSM8K 512-token cap artifact:** Capping GSM8K at `max_new_tokens=512` asymmetrically truncates Qwen3.5-4B (`29–33/300` vs. `16–20/300` baseline), making hybrid bf16 look `−2.33%` worse. Raising `max_new_tokens=1024` flips Qwen3.5-4B ahead of baseline (`+1.11%`, 3 paired seeds).
- **HF `bitsandbytes` NF4 on CPU blows up RAM:** On a 15 GB laptop CPU, HF NF4 peaked at **10.70 GB RSS** at **0.22 tok/s** for Qwen3.5-4B (worse than bf16's 8.64 GB!), while `llama.cpp` `Q4_K_M` GGUF (`--parallel 1`) peaked at **4.34 GB RSS** at **7.4–7.5 tok/s** and matched GPU accuracy on the seed-0 subset.
- **SuRe replay LoRA negative result:** On LoCoMo + MemoryAgentBench slices, an aggressive replay schedule (30 steps, lr `5e-4`) trades away full-context QA (`0.722 → 0.321` on Qwen3.5-4B) for partial no-context recall (`0.0 → 0.321`), while a gentle schedule (5 steps, lr `1e-4`) preserves full-context QA (`0.722 → 0.722`) with zero no-context gain. Do not enable replay LoRA by default for long-context QA.

---

## Repository Structure

```text
docs/
  serving_config.md               Locked vLLM launch configs, capacity/speed tables, limits
  memory_efficiency_report.md     Full normative spec and §8–§12 measured tables
  random_question_eval.md         Seeded 20-question randomized capability smoke test spec
src/plastic_core/
  harness/memory.py               Analytic + runtime KV/recurrent-state memory accounting (dense, GDN, Mamba-2)
  backbone/hf_loader.py           Text-only HF loader (including AWQ VLM→text ignore-path mirroring)
  backbone/hf_cache.py            Strict Hugging Face snapshot resolver
  benchmarks/generators.py        Deterministic associative-recall stream generator
experiments/
  mem_profile.py                  Modal L40S memory & prefill/decode profiler (HF / FLA / NF4)
  capability_eval.py              Multi-seed paired MMLU-Pro / GSM8K / IF / recall evaluator (HF)
  vllm_bench.py                   vLLM 0.36 KV-capacity & 1k–64k speed benchmark
  vllm_capability_eval.py         vLLM serving-path paired capability evaluator
  vllm_speed_extras.py            MTP / n-gram speculative decoding & concurrency throughput
  hf_quant_cache_bench.py         Custom HF Int4KVLayer + Int8StateLayer hybrid cache probe
  local_gguf_eval.py              Stdlib-only CPU llama-server evaluator
  local_question_bank.py          60-item pool → seeded stratified 20-question eval bank
  question_bank_grader.py         Deterministic grader for the 20-question bank
  analyze_*.py                    Paired McNemar significance & summary analyzers
  results/                        Verified JSON/text summary artifacts
tests/                            Unit tests (memory accounting, HF loader, cache resolver, generators)
```

---

## Quick Start

```bash
python -m venv .venv
# activate .venv, then:
pip install -e ".[dev]"
pytest -q
```

Notes:
- The Python import package name stays `plastic_core` for compatibility with the benchmark scripts; `tests/test_hf_loader.py` skips torch-only tests automatically if PyTorch is not installed.
- `experiments/results/` ships verified **summary** artifacts (per-seed raw JSONs and raw run logs are omitted to keep the repository compact; running the `analyze_*.py` scripts requires first generating per-seed raw JSONs with the Modal evaluators).

### Example: analytic hybrid memory accounting (no GPU required)

```python
from plastic_core.harness.memory import config_memory_model, projected_quantized_memory

qwen35_cfg = {
    "hidden_size": 2560,
    "num_hidden_layers": 32,
    "num_attention_heads": 16,
    "layer_types": ["linear_attention"] * 24 + ["full_attention"] * 8,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
}
print(config_memory_model(qwen35_cfg))
print(projected_quantized_memory(qwen35_cfg, kv_bits=4, state_bits=16))
```

### Locked vLLM serving config

See [`docs/serving_config.md`](docs/serving_config.md) for the exact `vllm==0.36.0` launch parameters (`QuantTrio/Qwen3.5-4B-AWQ` + `fp8` KV + `bfloat16` state, and `ibm-granite/granite-4.0-h-micro` + dynamic `fp8` + `fp8` KV + `bfloat16` state).

### Companion CPU optimization & upstream PRs

See [`docs/bonsai_cpu_optimization.md`](docs/bonsai_cpu_optimization.md) (data under `experiments/results/bonsai_cpu/`) for a companion DDR4-2400 roofline & AVX2 kernel study running `Ternary-Bonsai-2.5-27B-PTQ1_0` on a 16.8 W 4-core laptop CPU (~3.2× decode, 2× prefill, <7.5 GiB RSS).

Related upstream CPU kernel PRs tested on the same 4-core AVX2 laptop (`i5-8265U`):
- [`ggml-org/llama.cpp#36193`](https://github.com/ggml-org/llama.cpp/pull/36193) — plain-AVX2 `Q4_K` 8x8 GEMV/GEMM kernels (+25.8%–28.6% prefill / +4.4% decode on `Qwen3.5-4B-Q4_K_M`, +31.3%–33.1% prefill / +4.6% decode on `granite-4.0-h-micro-UD-Q4_K_XL`, zero extra RSS, exact 5-digit perplexity parity).
- [`PrismML-Eng/llama.cpp#564`](https://github.com/PrismML-Eng/llama.cpp/pull/564) — AVX2 `PTQ1_0` `nat4` `Q8_K` GEMV/GEMM + row-fused Gated DeltaNet for `Ternary-Bonsai-2.5-27B`.

---

## Tooling & Reproducibility Note

All code, benchmark harnesses, analysis scripts, and write-ups in this repository were written and reviewed with AI coding assistants (DeepSeek and Google Antigravity, with pre-publish audits by DeepSeek-V4.1-Flash) under my direction (I did not write the code myself). Every reported metric is backed by real Modal L40S GPU and local CPU runs, committed summary artifacts under `experiments/results/` (including independent L40S spot-checks `retest_vllm_*.json`), and passing unit tests (`pytest`).

