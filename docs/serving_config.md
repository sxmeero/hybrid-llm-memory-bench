# Serving Configuration — Locked Memory-First Recipe

Concise, reproducible serving configuration fusing the locked recipe and the measured
vLLM 0.36.0 numbers (L40S 48 GB, `experiments/vllm_bench.py`). Summary artifacts:
`experiments/results/fix_summary.json` and `experiments/results/vllm_kv_dtype_probe.json`;
full result tables: `docs/memory_efficiency_report.md` §9-§12.

## Recipe

| component | choice | measured evidence |
|---|---|---|
| backbone | `Qwen/Qwen3.5-4B` (32 layers: 24 Gated DeltaNet linear + 8 full attention) | capability parity/better vs `Qwen/Qwen3-4B-Instruct-2507` |
| serving weights | **`QuantTrio/Qwen3.5-4B-AWQ`** (W4A16, Marlin kernels; recommended) or `Hob-forge/Qwen3.5-4B-FP8` (block-wise e4m3, 5.65 GB) | QuantTrio AWQ lossless vs bf16 on 3 paired seeds (+0.03% MMLU p=0.95, +0.22% GSM8K p=0.75); FP8 −0.40% MMLU, −1.00% GSM8K, 130 tok/s; `cyankiwi/Qwen3.5-4B-AWQ-4bit` and `axteam/Qwen3.5-4B-AWQ-4bit` fail the gate (−4.4% / −2.7% MMLU seed 0) |
| HF weights (offline/bench) | `Qwen/Qwen3.5-4B` NF4 (bitsandbytes) or QuantTrio AWQ | resident 3.324 GB NF4 / 3.287 GB AWQ vs 8.512 GB bf16; NF4 GSM8K 0.9533 at max_new 1024 (seed 0) |
| KV cache | `--kv-cache-dtype fp8` | 1.88x KV capacity over hybrid bf16; accuracy-neutral on MMLU/GSM8K/IF (seed 0: +0.50% MMLU p=0.13, +0.33% GSM8K p=0.74); int8/int4_per_token_head also accuracy-neutral seed 0 |
| recurrent state | `--mamba-ssm-cache-dtype bfloat16` | +4.8% KV capacity, state bytes halve, speed unchanged |
| long-context serving | `--max-model-len 66560` for 64k prompts | see §"Long context" below |
| speculative decoding | optional MTP (`speculative_config={"method":"mtp","num_speculative_tokens":3}`) or n-gram | MTP 1.55x/1.39x decode at 1k/4k (1.0x at 16k); n-gram 3.1-3.3x on repetitive prompts (upper bound); draft model Qwen3.5-0.8B fails in vLLM 0.36 |
| retention add-on | optional **gentle** SuRe replay LoRA (rank 4, q_proj/v_proj, 0.92 MB, 5 steps/episode, lr 1e-4) | preserves full-context (LoCoMo 0.722→0.722, MAB 1.00→1.00); aggressive 30-step schedule degrades full-context (0.722→0.321) |

Baseline for comparison: `Qwen/Qwen3-4B-Instruct-2507` bf16.

## vLLM launch

Exact kwargs used by `experiments/vllm_bench.py` (vLLM 0.36.0, verified):

```python
from vllm import LLM

llm = LLM(
    model="QuantTrio/Qwen3.5-4B-AWQ",
    dtype="bfloat16",
    kv_cache_dtype="fp8",
    mamba_ssm_cache_dtype="bfloat16",
    max_model_len=66560,
    gpu_memory_utilization=0.80,
    language_model_only=True,          # drop the Qwen3.5 vision tower
    enable_prefix_caching=False,
    enable_extensible_kv_cache=False,
    max_num_seqs=1,                    # benchmark config; raise for concurrent serving
    max_num_batched_tokens=66560,      # = max_model_len for single long requests
)
```

The equivalent `vllm serve` flags are `--dtype bfloat16 --kv-cache-dtype fp8
--mamba-ssm-cache-dtype bfloat16 --max-model-len 66560 --gpu-memory-utilization 0.80`
(plus `--max-num-batched-tokens 66560`, `--max-num-seqs 1` for the benchmark config);
verify the text-only flag name against `vllm serve --help` on the target version.

Notes:
- `language_model_only=True` drops the Qwen3.5 vision tower (text-only serving).
- `enable_prefix_caching=False` in all benchmark runs (pure prefill/decode measurements);
  turn it on for production workloads that share prefixes, at the cost of extra block-hash
  memory.
- `max_num_batched_tokens` was set equal to `max_model_len` for single long requests. For
  multi-tenant serving, cap it (e.g. 8192) to bound activation memory and enable chunked
  prefill; KV capacity is unchanged.
- `max_model_len` must be at least prompt + output tokens. A 64k prompt needs
  `max_model_len >= 65537` (benchmarks use 66560); `max_model_len=65536` rejects a 65536-token
  prompt with `VLLMValidationError`.
- `gpu_memory_utilization=0.80` on the 48 GB L40S leaves ~9 GB headroom for activations;
  raising it to 0.90 increases KV capacity proportionally but reduces prefill headroom at
  64k.

## Measured KV capacity (L40S, `gpu_memory_utilization=0.80`, `max_model_len=20480`)

| config | KV tokens | vs baseline | block / blocks | model load GiB |
|---|---:|---:|---|---:|
| Qwen3-4B-Instruct-2507 bf16 | 192,256 | 1.00x | 64 / 3004 | 7.64 |
| Qwen3.5-4B bf16 (auto) | 780,340 | 4.06x | 576 / 1486 | 7.92 |
| Qwen3.5-4B bf16 + fp8 KV | 1,463,389 | 7.61x | 1088 / 1572 | 7.92 |
| Qwen3.5-4B bf16 + int8_per_token_head KV | 1,441,978 | 7.50x | 1088 / 1549 | 7.92 |
| Qwen3.5-4B bf16 + int4_per_token_head KV | 2,553,698 | 13.28x | 2048 / 1621 | 7.92 |
| Qwen3.5-4B bf16 + bf16 state | 817,671 | 4.25x | 320 / 2675 | 7.92 |
| Qwen3.5-4B-AWQ-4bit (auto) | 920,024 | 4.79x | 576 / 1752 | 3.20 |
| QuantTrio AWQ + fp8 KV + bf16 state (accuracy-first) | 1,736,073 | 9.03x | 576 / 3306 | 4.93 |
| cyankiwi AWQ + fp8 KV + bf16 state (speed-first) | 1,838,998 | 9.57x | 576 / 3502 | 3.21 |
| AWQ + int4_per_token_head KV + bf16 state | 3,349,410 | 17.42x | 1088 / 3598 | 3.21 |

`int8_per_token_head` / `int4_per_token_head` are vLLM 0.36 KV-cache dtypes (accepted by
`vllm.config.cache` and the Triton attention backend; per-token-head scales). On the
Qwen3.5-4B seed-0 capability suite they are accuracy-neutral vs bf16 KV (fp8/int8/int4:
MMLU +0.50/+0.50/+0.90%, GSM8K +0.33/+0.33/−0.67%, IF 1.00; §12.3). Do not generalize
this to Granite: there fp8/int8 KV drop IF to 0.90 and int4 KV fails (MMLU −5.30%).
Block sizes grow to match the mamba page (1088 for int8 / AWQ+int4, 2048 for bf16+int4),
so the capacity gain is not a clean 2x/4x of attention KV.

## Measured prefill / decode speed (tok/s, `max_num_seqs=1`)

At `max_model_len=20480`:

| config | prefill @1k / 4k / 8k / 16k | decode @1k / 4k / 8k / 16k |
|---|---|---|
| Qwen3-4B-Instruct-2507 bf16 | 22,488 / 22,565 / 19,330 / 15,221 | 79.7 / 75.5 / 70.9 / 61.3 |
| Qwen3.5-4B bf16 | 20,783 / 22,949 / 21,532 / 19,791 | 78.9 / 77.8 / 76.3 / 74.2 |
| Qwen3.5-4B bf16 + fp8 KV | 20,467 / 22,649 / 21,034 / 18,976 | 80.5 / 78.7 / 77.9 / 76.3 |
| Qwen3.5-4B bf16 + int8_per_token_head KV | 19,858 / 21,125 / 18,807 / 15,677 | 79.6 / 78.6 / 76.9 / 75.9 |
| Qwen3.5-4B bf16 + int4_per_token_head KV | 19,389 / 20,258 / 17,610 / 14,992 | 78.6 / 77.4 / 75.6 / 74.1 |
| Qwen3.5-4B bf16 + bf16 state | 20,468 / 22,850 / 21,359 / 19,654 | 80.3 / 78.7 / 77.7 / 74.0 |
| Qwen3.5-4B-AWQ-4bit (auto) | 23,535 / 23,660 / 22,097 / 20,684 | 167.7 / 163.0 / 160.3 / 141.5 |
| QuantTrio AWQ + fp8 KV + bf16 state | 16,656 / 22,281 / 21,000 / 19,267 | 133.7 / 120.6 / 116.1 / 116.9 |
| cyankiwi AWQ + fp8 KV + bf16 state | 22,718 / 22,846 / 21,361 / 19,597 | 171.5 / 168.5 / 163.9 / 162.1 |
| AWQ + int4_per_token_head KV + bf16 state | 21,065 / 20,348 / 17,595 / 15,062 | 165.7 / 158.7 / 155.3 / 147.6 |

## Long context (32k / 64k)

Same L40S, `gpu_memory_utilization=0.80`, `max_model_len=66560`, `max_num_batched_tokens=66560`,
contexts 32768 and 65536 tokens.

| config | KV tokens | blocks | 32k prefill / decode | 64k prefill / decode |
|---|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 bf16 | 168,256 | 64 / 2629 | 10,885 / 49.8 | 6,970 / 36.3 |
| Qwen3.5-4B bf16 | 727,126 | 576 / 1300 | 17,048 / 69.5 | 14,219 / 53.6 |
| AWQ + fp8 KV + bf16 state (locked) | 1,750,695 | 576 / 3130 | 17,365 / 155.4 | 14,103 / 119.6 |

- Capacity ratio at the same `max_model_len=66560`: hybrid bf16 **4.32x** baseline
  (727,126 vs 168,256); locked AWQ stack **10.41x** baseline (1,750,695 vs 168,256).
  Capacity is slightly lower than the `max_model_len=20480` rows (780,340 / 1,838,998)
  because the larger `max_model_len` / `max_num_batched_tokens` reservation leaves less of
  the 80% budget for KV blocks.
- Decode at 64k: hybrid bf16 53.6 vs baseline 36.3 tok/s (+47.6%); locked AWQ stack 119.6
  tok/s (**3.29x** baseline). Prefill at 64k: hybrid bf16 14,219 vs baseline 6,970 (+104%);
  locked stack 14,103 (+102%). At 32k decode: 69.5 (+39.6%) and 155.4 (3.12x).
- 64k fits in a single 48 GB L40S at 80% GPU budget with the locked stack (26.3x concurrency
  at 64k tokens/request, vs 2.53x baseline).

## Memory model (measured / projected)

- Hybrid full-attention KV: 32,768 B/token bf16 (4.5x smaller than Qwen3-4B's 147,456
  B/token); fp8 halves attention KV to 16,384 B/token.
- Fixed recurrent/conv state: 51.90 MB fp32; bfloat16 state halves the recurrent part
  (projected ~26.7 MB; conv stays bf16).
- Resident weights: 8.512 GB bf16 / 3.324 GB NF4 / 3.287 GB AWQ (HF); vLLM model load
  3.20 GiB AWQ vs 7.92 GiB bf16.

## Known limits

- **8-bit GDN recurrent state is not supported in vLLM 0.36**: `--mamba-ssm-cache-dtype int8`
  fails Triton validation; with `--mamba-backend flashinfer --use-replayssm` model init raises
  "supported only for Mamba2 layers". Supported GDN
  state dtypes: float32 / float16 / bfloat16.
- **KV-cache quantization accuracy (measured, §12.3)**: in the vLLM serving path on the
  Qwen3.5-4B seed-0 suite, `fp8`, `int8_per_token_head` and `int4_per_token_head` KV are all
  accuracy-neutral vs bf16 KV (MMLU +0.50/+0.50/+0.90%, GSM8K +0.33/+0.33/−0.67%, all
  p>0.05; IF 1.00). Capacity: fp8 1.88x, int8 1.85x, int4 3.27x hybrid bf16 (2.55M tokens
  on bf16, 3.35M with AWQ + bf16 state). The fp8-KV recipe is now validated on both
  accuracy and capacity.
- **AWQ quality is checkpoint-specific (§12.3)**: `QuantTrio/Qwen3.5-4B-AWQ` matches hybrid
  bf16 across 3 paired seeds (MMLU +0.03% p=0.95, GSM8K +0.22% p=0.75, IF 1.00);
  `cyankiwi/Qwen3.5-4B-AWQ-4bit` (−4.4% MMLU) and `axteam/Qwen3.5-4B-AWQ-4bit` (−2.7%)
  fail the gate in the same harness. `Hob-forge/Qwen3.5-4B-FP8` is within gate (−0.40%
  MMLU, −1.00% GSM8K, p>0.3) at 5.65 GB and 130 tok/s. The §11.1 AWQ failure was a
  checkpoint/calibration issue, not an inherent AWQ limit.
- **GSM8K truncation artifact fixed (§12.3)**: with `max_new_tokens=1024`, hybrid bf16 beats
  the baseline (MMLU +1.40% p=0.13, GSM8K +1.11% p=0.18, 3 paired seeds); the §11.1
  "hybrid GSM8K −2.33% (p=0.031)" came from the 512-token generation cap. Use
  `max_new_tokens >= 1024` for GSM8K evals on these models.
- **Granite 4.0 cross-family addendum (§12.1-12.2)**: for `ibm-granite/granite-4.0-h-micro`
  use **vLLM dynamic FP8 weights** (`quantization="fp8"`) + fp8 KV + bf16 state; NF4 fails
  the accuracy gate on Granite (hybrid GSM8K −3.22%, IF −15%; dense MMLU −2.33%, GSM8K
  −3.00%). FP8 passes (paired vs vLLM bf16: hybrid MMLU −0.50% p=0.26, GSM8K +1.11%
  p=0.22; dense MMLU −0.87% p=0.031, GSM8K +1.11% p=0.21) and gives 5,367,954 KV tokens
  (27.9x Qwen3-4B baseline), 150-155 tok/s decode, 29,045/143.3 tok/s at 64k, 531-541
  tok/s with n-gram speculative on the repetitive anchor; on natural prompts n-gram is
  slower than plain (plain 359/211/257 vs n-gram 218/156/130 tok/s decode at 1k/4k/16k).
  fp8/int8 KV are MMLU/GSM8K-neutral but drop IF to 0.90 (two deterministic cases, 3
  seeds); **int4 KV is not safe on Granite hybrid** (MMLU −5.30%, p<0.0001). Long-context
  recall under the default prompt
  is 0.667 vs dense 0.875, but a retrieval-focused system prompt brings it to 0.875
  (seed-0 probe).
- **SuRe replay LoRA**: the aggressive 30-step schedule hurts full-context accuracy while
  improving no-context recall (§11.2); the **gentle** 5-step / lr 1e-4 schedule preserves
  full-context accuracy but gives no no-context gain (§12.5). Use gentle only if retention
  consolidation is needed; never aggressive for long-context QA.
