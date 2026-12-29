# Memory & Speed Efficiency Specification (hybrid backbone + quantization)

> **Export note:** This public repository ships the verified **summary artifacts** in `experiments/results/` (such as `capability_multiseed_summary.json`, `granite_multiseed_summary.json`, `fix_summary.json`, `random_questions_summary_s20261228.json`, `gguf_*.json`, `official_retention_*.json`, and `*_hf_quant_cache_bench.json`). Historical per-seed raw JSONs, `experiments/logs/`, and retired pre-pivot scripts referenced in archival notes below are omitted from this export.

This spec defines the primary efficiency metrics, measurement protocol, and acceptance gates
for the memory-first direction.

## 1. Objective (owner-clarified)

**Keep most or all of the baseline's accuracy, speed, and retention while shrinking RAM/VRAM
per token and/or resident memory.** Memory is the primary efficiency target; energy is reported
as an estimate from measured `local-cpu-host` $J_u$ and measured $a$, $u$ (no gate-aware RAPL run is
required). The block-sparse plastic shell is **not** a memory-shrink lever: it is additive to
frozen weights (0x stored-memory shrink) and only reduces active compute/update work. It is
archived as a secondary prototype (`src/plastic_core/fast_store/block_sparse_shell.py`).
SuRe replay LoRA consolidation remains an optional retention add-on.

Primary candidate: **Qwen3.5 hybrid linear-attention backbone** (3:1 Gated DeltaNet + full
attention, Apache-2.0) plus quantization (4-bit weights, 4-bit KV, 8-bit recurrent state with
error feedback) and production kernels (vLLM/FLA/FlashAttention) for speed parity. Baseline:
`Qwen/Qwen3-4B-Instruct-2507` (pure full-attention GQA, cached in Modal `hf-cache`).

## 2. Normative Memory Definitions

All byte counts use one byte = 8 bits. Reports must state whether a number is **measured**
(runtime introspection) or **analytic/projected** (config arithmetic, clearly labeled lower
bound).

- **Resident weight bytes $M_w$:** live GPU bytes after model load and before any forward,
  measured as `torch.cuda.memory_allocated()` (report `memory_reserved()` separately as
  allocator-level). Logical parameter/buffer storage from `summarize_model(model)` is reported
  alongside; for quantized modules, measured GPU bytes is authoritative because quantization
  scales/zero-points are stored in auxiliary tensors.
- **KV cache bytes per token $m_{\mathrm{kv}}$:** bytes of stored full-attention K/V entries
  per context token, batch size 1. Measured as the slope of
  `attention_kv_bytes(length)` over context lengths `{1k, 4k, 8k, 16k}` (`fit_linear_growth`
  in `plastic_core.harness.memory`); worst absolute residual from the linear fit must be
  reported. Cross-check against the analytic value
  $m_{\mathrm{kv}} = N_{\mathrm{full}} \cdot 2 \cdot H_{\mathrm{kv}} \cdot d_{\mathrm{head}}
  \cdot b_{\mathrm{kv}}$, where $N_{\mathrm{full}}$ is the number of full-attention layers,
  $H_{\mathrm{kv}}$ the KV head count, $d_{\mathrm{head}}$ the attention head dim, and
  $b_{\mathrm{kv}}$ bytes per KV element.
- **Recurrent state bytes $M_{\mathrm{rec}}$:** fixed stored delta-rule state of linear-attention
  layers (constant in context length). For Gated DeltaNet layers,
  $M_{\mathrm{rec}} = N_{\mathrm{lin}} \cdot H_v \cdot d_k \cdot d_v \cdot b_{\mathrm{state}}$
  (state dtype from the config, e.g. `mamba_ssm_dtype: float32`).
- **Conv state bytes $M_{\mathrm{conv}}$:** fixed short-convolution state of linear-attention
  layers, $N_{\mathrm{lin}} \cdot (2 H_k d_k + H_v d_v) \cdot K_{\mathrm{conv}} \cdot b_{\mathrm{model}}$.
- **Fixed state bytes $M_{\mathrm{fixed}} = M_{\mathrm{rec}} + M_{\mathrm{conv}}$:** total
  context-independent cache. Reported per model from both runtime cache summary and config.
- **Total cache bytes $M_{\mathrm{cache}}(L) = m_{\mathrm{kv}} \cdot L + M_{\mathrm{fixed}}$**
  (attention layers may have intercept corrections; `other_bytes` must be reported, not
  dropped).
- **Peak VRAM $M_{\mathrm{peak}}(L)$:** `torch.cuda.max_memory_allocated()` over a single
  prefill of length $L$ from a clean allocator state; also reported for a fixed decode loop
  after that prefill. `max_memory_reserved()` is reported separately.
- **Activation/workspace bytes $M_{\mathrm{work}}(L) = M_{\mathrm{peak}}(L) - M_w - M_{\mathrm{cache}}(L)$:**
  temporary activations, logits, and kernel workspace at peak. Negative values indicate
  measurement overlap and must fail the run rather than be clamped.
- **Per-token working memory (headline):** $m_{\mathrm{kv}}$ + amortized workspace note; the
  resident-vs-cache split is always reported separately so a shrink in one is never presented
  as a shrink in the other.
- **Quantization projections (analytic lower bound):** replace $b_{\mathrm{kv}}$ with
  `kv_bits/8` and $b_{\mathrm{state}}$ with `state_bits/8` in the formulas above; conv state
  stays at model dtype. **Excludes** per-group scales/zero-points and kernel workspace
  (~1-3% overhead in practice) and must be labeled `projected`, never `measured`.

## 3. Speed Definitions

- **Prefill tokens/s** $= L / t_{\mathrm{prefill}}$ with CUDA synchronized around one prefill
  into a fresh cache at length $L$ (batch 1, warm kernels after one warmup forward).
- **Decode tokens/s** $= n_{\mathrm{decode}} / t_{\mathrm{decode}}$ for greedy single-token
  steps on the resulting cache, CUDA synchronized around the loop (default 16 steps, batch 1).
- Model dtype/load path, `transformers`/torch versions, GPU name, and attention backend must be
  recorded with each measurement. Raw Hugging Face eager/SDPA numbers are not a production
  speed claim: speed-parity acceptance requires a production kernel path (vLLM/FLA/
  FlashAttention) measured on the same L40S.

## 4. Accuracy & Retention Anchor Definitions

- **Fixed-text anchor NLL:** mean next-token NLL over the first 512 tokens of the deterministic
  `ANCHOR_TEXT` passage in `experiments/mem_profile.py` (per-model tokenizer), with all logits
  finite. Used as a cheap quantization-damage anchor and regression check, not as a capability
  benchmark.
- **Golden greedy continuation:** first 4 greedy next tokens after `"The capital of France is"`
  (recorded verbatim; finite-logits assert enforced). Sanity check for degenerate quantization.
- **Retention parity:** evaluated with the chat-template protocol in
  `docs/specs/retention_consolidation.md` (`forced_choice_acc` and `value_nll` on 16 facts).
  Optional SuRe replay LoRA consolidation (`experiments/diag_sure_retention.py`) is re-run on
  the chosen backbone if context-free retention falls short of the baseline.

## 5. Measurement Protocol

Implemented by `experiments/mem_profile.py` on Modal L40S (`hf-cache` volume mounted at
`/root/.cache/huggingface`; never commit weights):

1. Check free disk in the volume before any download; fail loudly if
   `free < min_free_gb` for an uncached model.
2. Load model (`dtype=bfloat16`; optional `quantize_weights=nf4` via bitsandbytes
   `BitsAndBytesConfig` with 4-bit NF4, bf16 compute, no double quant), record
   `transformers`/torch versions, GPU name/VRAM, model class, and resident bytes.
3. Run one warmup prefill (64 tokens) plus 2 warmup decode steps to initialize lazy kernels
   (FLA/Triton compiles the recurrent decode shape lazily), then release the cache.
4. Measure fixed-text anchor NLL and golden greedy continuation.
5. For each context length in `{1024, 4096, 8192, 16384}`: fresh cache prefill timing and peak
   VRAM; `summarize_cache` breakdown; fresh decode timing and peak VRAM; assert finite logits
   at every step; release cache between lengths and report `M_work` per formula above.
   Prefill/decode forwards pass `logits_to_keep=1` when supported (Qwen3.5/Qwen3 in
   transformers 5.x) so only the last-position logits are materialized; otherwise a
   `[seq, vocab]` logits tensor (~8 GB at 16k tokens, 248k vocab) would dominate peak VRAM and
   does not reflect the production serving path. The fixed-text anchor NLL still uses full
   sequence logits at 512 tokens.
6. Fit `m_kv` and fixed state from the lengths; cross-check analytic layout from
   `config_memory_model(model.config)`; emit analytic 4-bit KV + 16/8/6-bit state projections.
7. Write raw JSON to `experiments/results/<run_id>_mem_profile.json`; no metrics are edited by
   hand.

Runtime pins: the Qwen3.5 architecture (`qwen3_5`) is only present in `transformers>=5.25`
(verified absent in 4.57.6 / 5.24.1, present in 5.25.0+); `mem_profile.py` pins
`transformers==5.27.1`. The legacy delta-Mem runners/tests keep `transformers>=4.51,<5`
(transformers 5.24 cached generation with delta-Mem produced degenerate output). Do not merge
the pins into one shared image.

## 6. Acceptance Gates (do not overclaim)

- **Capability:** within ~1-2% of baseline on the matched capability suite, or documented
  per-task boundary.
- **Retention:** within one fact / stated NLL tolerance on the retention protocol; optional
  SuRe replay consolidation reported separately with its resident memory overhead.
- **Speed:** at or above baseline on the same L40S using production kernels.
- **Memory:** measured ~2-2.5x reduction in cache and/or resident weights at near-lossless
  quality; ~3-4x reduction is acceptable only with measured 1-3% accuracy tradeoff. Report
  measured numbers separately from analytic projections; never claim 100% parity at shrunken
  memory beyond what was measured.

## 7. Harness API (`src/plastic_core/harness/memory.py`)

- `config_memory_model(config, ...)` — analytic layer layout, KV bytes/token, recurrent/conv
  state bytes for pure-attention and hybrid configs (reads `text_config` when nested).
- `projected_quantized_memory(config, kv_bits=..., state_bits=...)` — quantized lower-bound
  bytes and baseline fractions.
- `summarize_cache(cache)` -> `CacheSummary` — runtime cache bytes by category
  (`attention_kv_bytes`, `recurrent_state_bytes`, `conv_state_bytes`, `other_bytes`, dtype
  split) for transformers >=5 hybrid caches, legacy 4.x `key_cache`/`value_cache`, and generic
  fallback (unrecognized tensors go to `other_bytes`, never dropped).
- `summarize_model(model)` — logical parameter/buffer bytes and dtype split.
- `fit_linear_growth(points)` — least-squares slope/intercept/residual for cache-vs-length.
- Unit tests: `tests/test_memory.py`.

## 8. Measured results (2026-12-28, L40S, transformers 5.27.1)

Artifacts: `experiments/results/*_mem_profile*.json` from `experiments/mem_profile.py` and
`experiments/results/*_retention_hybrid_*.json` from `experiments/retention_hybrid.py`.
`hf` = pure PyTorch/SDPA inside transformers 5.27.1 with hub kernels disabled (`USE_HUB_KERNELS=NO`);
`fla` = `flash-linear-attention 0.6.2` kernels picked up for Qwen3.5 Gated DeltaNet layers
(`causal_conv1d` still falls back to reference PyTorch). `nf4` = bitsandbytes 4-bit NF4 weights
(bf16 compute, no double quant). **KV and recurrent/conv caches are still bf16/fp32 in all
measured rows** (runtime cache quantization is measured in vLLM in §10.4, not in this HF
harness).

| model | weights | kernels | resident GB | KV B/tok | fixed MB | cache@16k MB | peak@16k GB | workspace@16k MB | prefill@16k tok/s | decode@16k tok/s | anchor NLL |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | bf16 | hf | 8.102 | 147456 | 0.00 | 2415.9 | 11.818 | 1300.5 | 12104 | 46.7 | 0.9466 |
| Qwen3-4B-Instruct-2507 | nf4 | hf | 2.853 | 147456 | 0.00 | 2415.9 | 6.570 | 1300.5 | 11692 | 40.0 | 0.9573 |
| Qwen3.5-4B | bf16 | hf | 8.512 | 32768 | 51.90 | 588.8 | 12.793 | 3692.3 | 7524 | 36.7 | 0.8494 |
| Qwen3.5-4B | bf16 | fla | 8.512 | 32768 | 51.90 | 588.8 | 10.977 | 1876.2 | 12969 | 38.5 | 0.8487 |
| Qwen3.5-4B | nf4 | hf | 3.324 | 32768 | 51.90 | 588.8 | 7.607 | 3694.2 | 7553 | 28.8 | 0.8556 |
| Qwen3.5-4B | nf4 | fla | 3.324 | 32768 | 51.90 | 588.8 | 5.790 | 1878.0 | 12672 | 31.9 | 0.8539 |
| Qwen3.5-2B | bf16 | hf | 3.764 | 12288 | 19.76 | 221.1 | 5.976 | 1991.0 | 16334 | 48.8 | 0.8777 |
| Qwen3.5-0.8B | bf16 | hf | 1.530 | 12288 | 19.76 | 221.1 | 3.641 | 1890.3 | 20306 | 53.7 | 0.9798 |

| model | weights | kernels | peak@1k GB | peak@4k GB | peak@8k GB | decode@1k tok/s | prefill@4k tok/s |
|---|---:|---|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | bf16 | hf | 8.366 | 9.031 | 9.960 | 43.7 | 18722 |
| Qwen3-4B-Instruct-2507 | nf4 | hf | 3.151 | 3.782 | 4.711 | 38.3 | 17254 |
| Qwen3.5-4B | bf16 | hf | 8.847 | 9.623 | 10.680 | 35.8 | 8960 |
| Qwen3.5-4B | bf16 | fla | 8.723 | 9.167 | 9.771 | 38.4 | 16140 |
| Qwen3.5-4B | nf4 | hf | 3.647 | 4.440 | 5.493 | 28.2 | 8854 |
| Qwen3.5-4B | nf4 | fla | 3.531 | 3.981 | 4.584 | 32.2 | 15621 |
| Qwen3.5-2B | bf16 | hf | 3.924 | 4.332 | 4.880 | 47.3 | 18525 |
| Qwen3.5-0.8B | bf16 | hf | 1.685 | 2.074 | 2.596 | 50.1 | 22259 |

Key observations (all measured):

- **Hybrid cache math matches config exactly.** Qwen3.5-4B: 32,768 B/token KV (4.5x smaller
  than Qwen3-4B's 147,456 B/token) + 51.90 MB fixed state (50.33 MB fp32 recurrent + 1.57 MB
  conv + 192 B accounting). Linear fit residual 0 B. Total cache at 16k = 588.8 MB vs 2,415.9 MB
  for Qwen3-4B = **4.10x smaller**. Qwen3.5-2B/0.8B: 12,288 B/token KV + 19.76 MB fixed.
- **Text-only load drops vision/MTP weights.** `AutoModelForCausalLM` resolves Qwen3.5 to
  `Qwen3_5ForCausalLM` (ignores `model.visual.*`, `mtp.*`): resident 8.512 GB bf16 from a
  9.34 GB repo (2B: 3.764/4.57 GB; 0.8B: 1.530/1.77 GB).
- **NF4 weights:** Qwen3.5-4B resident 8.512 -> 3.324 GB (**2.56x**); Qwen3-4B-Instruct
  8.102 -> 2.853 GB (**2.84x**). Embeddings/lm_head stay bf16 (1.27 GB Qwen3.5-4B; 0.78 GB
  Qwen3-4B), capping the shrink; measured resident exceeds logical tensor storage by ~0.26 GB
  (bitsandbytes quant state). Anchor NLL delta: hybrid +0.006 (0.8494 -> 0.8556); Qwen3 +0.011
  (0.9466 -> 0.9573); golden continuation unchanged.
- **FLA kernel effect:** hybrid bf16 prefill@16k 7,524 -> 12,969 tok/s (1.72x), workspace@16k
  3,692 -> 1,876 MB, peak@16k 12.793 -> 10.977 GB. **NF4 + FLA vs bf16 baseline:** peak@16k
  5.790 vs 11.818 GB (**2.04x lower**), resident 3.324 vs 8.102 GB (**2.44x lower**), cache
  588.8 vs 2415.9 MB (**4.10x lower**), peak@1k 3.531 vs 8.366 GB (2.37x lower).
- **Speed parity is NOT met in this Hugging Face harness.** NF4+FLA decode is 31.9 tok/s vs
  baseline bf16 46.7 (-32%); bf16+FLA is 38.5 (-18%). Prefill@16k is +5-7% faster than baseline,
  but prefill@4k is -17% and @1k is -40% (FLA) / -50% (hf). Decode parity needs a production
  serving path (vLLM/SGLang paged cache, CUDA graphs); production vLLM numbers are in §9-§10.
- Low-context peak for hybrid bf16 is slightly higher than baseline (8.723 vs 8.366 GB at 1k)
  because its resident weights are 0.41 GB larger; only NF4 brings peak below baseline at all
  lengths.
- **Anchor NLL is a quantization/sanity anchor, not a capability parity claim.** Matched
  capability parity is measured in §9 and §10.3.

**Analytic quantization projections (Qwen3.5-4B, lower bounds; scale overhead and kernel
workspace excluded, NOT measured):**

| setting | KV B/tok | recurrent MB | fixed MB | cache@16k MB | fraction of Qwen3.5 bf16 |
|---|---:|---:|---:|---:|---:|
| bf16 KV + fp32 state (measured) | 32768 | 50.33 | 51.90 | 588.8 | 1.00x |
| 8-bit KV + 16-bit state | 16384 | 25.17 | 26.74 | 295.2 | 0.50x |
| 4-bit KV + 16-bit state | 8192 | 25.17 | 26.74 | 161.0 | 0.27x |
| 4-bit KV + 8-bit state | 8192 | 12.58 | 14.16 | 148.4 | 0.25x |
| 4-bit KV + 6-bit state | 8192 | 9.44 | 11.01 | 145.2 | 0.25x |

Runtime hybrid KV/state quantization is **not** measured: transformers 5.27 `QuantizedCache`
supports full-attention-only models and raises on hybrid layer types; this needs vLLM or a
custom quantized cache wrapper (next step).

### Retention parity (H3)

Same protocol as `experiments/diag_sure_retention.py`: 16 facts (12 unique), 4 episodes x 4,
rank-4 alpha-8 LoRA on q_proj/v_proj, AdamW lr 5e-4, 30 steps/episode, no-context raw
continuation probes, transformers 5.27.1 for both rows:

| backbone | static FC / NLL | sequential FC / NLL | SuRe FC / NLL | LoRA modules / params / bf16 bytes |
|---|---:|---:|---:|---:|
| Qwen3.5-4B (`58dd966273e5_retention_hybrid_Qwen_Qwen3p5-4B.json`) | 0.4375 / 7.388 | 0.75 / 2.410 | **0.9375 / 1.389** | 16 / 458,752 / 0.92 MB |
| Qwen3-4B-Instruct-2507 control (`ece08e3520cc_...json`) | 0.5 / 10.112 | 0.6875 / 3.242 | **0.9375 / 1.465** | 72 / 1,474,560 / 2.95 MB |

Old 4.57.6 control (`diag_sure_retention.json`): static 0.5 / 10.112, sequential 0.5 / 3.035,
SuRe 0.9375 / 1.219. Qwen3.5-4B matches SuRe forced-choice parity (0.9375) with lower value NLL
than the same-image control and ~3.2x smaller adapter overhead (only the 8 full-attention layers
are adapted).

### Open items from §8 (superseded by §9-§10)

- Matched capability-suite parity: measured in §9 and the larger-sample table in §10.3.
- Production decode speed parity: measured in §9 (vLLM bf16) and §10.4 (fp8 KV, AWQ).
- AWQ/GPTQ weights: AWQ 4-bit measured in §10.2-§10.4; GPTQ not measured.
- Runtime 4-bit KV: fp8 KV measured in vLLM (§10.4); 4-bit KV and 8-bit GDN recurrent state
  remain unmeasured — vLLM 0.36 rejects quantized SSM state for Gated DeltaNet layers (§10.4).

## 9. Capability gate and vLLM serving benchmark (2026-12-28)

Artifacts: `experiments/results/*_capability_*.json` (`experiments/capability_eval.py`,
transformers 5.27.1, L40S, seed 0, thinking disabled for Qwen3.5 via
`enable_thinking=False`). MMLU-Pro prompt/scoring was validated against alternate prompt
variants on the baseline (`0.45` on a 60-question probe across chat/raw/leading-space
formats). Chat retention is static no-context forced-choice in the chat template; long
context recall embeds 8 keys in filler at 4k/16k tokens and scores forced-choice continuation
with the answer in context.

| model | weights | MMLU-Pro (n=300) | GSM8K (n=100) | IF (n=20) | chat retention FC / NLL | long-ctx 4k FC / NLL | long-ctx 16k FC / NLL | resident GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | bf16 | 0.4533 | 0.90 | 0.95 | 0.4375 / 13.936 | 0.875 / 12.326 | 0.875 / 11.594 | 8.102 |
| Qwen3.5-4B | bf16 | 0.4533 | 0.90 | 1.00 | 0.50 / 9.888 | 0.875 / 5.527 | 0.875 / 5.721 | 8.512 |
| Qwen3.5-4B | nf4 | 0.4567 | 0.90 | 1.00 | 0.50 / 9.821 | 0.875 / 5.610 | 0.875 / 5.974 | 3.324 |

Notes: GSM8K truncated generations count as wrong: baseline 6/100 truncated (`0.9468`
non-truncated), hybrid bf16 8/100 (`0.9565`), hybrid NF4 11/100 (`0.9888`); raw accuracy is
`0.90` for all three. Instruction-following failure on baseline is the letter-count prompt
("strawberry" answered 4). **Qwen3.5-4B NF4 matches or beats the baseline on every measured
gate; NF4 damage vs hybrid bf16 is within noise on this suite** (MMLU +0.003, GSM8K equal,
IF equal, chat retention NLL -0.067, long-context NLL +0.083/+0.180).

### vLLM 0.36.0 serving benchmark

Config: L40S, bf16, `max_model_len=20480`, `gpu_memory_utilization=0.80`, prefix caching off,
`max_num_seqs=1`, `max_num_batched_tokens=20480`, `enable_extensible_kv_cache=False`;
Qwen3.5 loaded with `language_model_only=True` (no vision tower). Prefill from a
`max_tokens=1` request; decode from `max_tokens=17` minus `max_tokens=1` (min of 2 repeats);
prompts are the deterministic anchor text tiled to the requested length.

| metric | Qwen3-4B-Instruct-2507 | Qwen3.5-4B | ratio |
|---|---:|---:|---:|
| KV token capacity at 80% GPU budget | 192,256 | 780,340 | **4.06x** |
| max concurrency at 20,480 tokens/request | 9.39x | 38.10x | 4.06x |
| num blocks / block size | 3004 / 64 | 1486 / 576 | — |
| resolved mamba_ssm_cache_dtype | — | float32 | — |
| weights + non-torch memory (vLLM log) | 7.64 GiB | 7.92 GiB | +0.28 GiB |
| peak activation (vLLM log) | 1.50 GiB | 1.51 GiB | — |
| KV cache memory in use (vLLM log) | 26.41 GiB | 26.12 GiB | — |
| prefill tok/s @1k / @4k / @8k / @16k | 22,488 / 22,565 / 19,330 / 15,221 | 20,783 / 22,949 / 21,532 / 19,791 | -8% / +2% / +11% / **+30%** |
| decode tok/s @1k / @4k / @8k / @16k | 79.7 / 75.5 / 70.9 / 61.3 | 78.9 / 77.8 / 76.3 / 74.2 | -1% / +3% / +8% / **+21%** |

The vLLM KV-capacity ratio (4.06x) independently confirms the HF cache measurement (4.10x):
Qwen3.5-4B fits ~4x more context tokens in the same KV memory pool. With production kernels,
the hybrid is near parity at short context (1k prefill -8%, decode -1%) and faster at long
context (16k prefill +30%, decode +21%), while baseline remains slightly smaller in static
weights (+0.28 GiB hybrid with language-model-only). **Speed parity gate is met at 8k-16k and
near-parity at 1k in bf16.**

### Acceptance status and recipe

Locked candidate recipe: **Qwen3.5-4B + 4-bit weights (AWQ for serving, NF4 for HF) + fp8 KV
cache + bfloat16 recurrent state + optional SuRe replay LoRA** (0.92 MB, 0.9375
forced-choice). Against bf16 Qwen3-4B-Instruct-2507:
- capability: parity or better on MMLU-Pro / GSM8K / IF / chat retention / 4k-16k recall;
  at MMLU-Pro n=1000 hybrid bf16 is +3.5% over baseline, NF4 +2.3%, AWQ -0.2% (all within or
  near paired 95% CI; see §10.3);
- retention: SuRe parity (0.9375), chat static better;
- speed: vLLM bf16 parity at 1k, +21-30% at 16k; AWQ 4-bit decode 2.1-2.6x baseline;
- memory: NF4/FLA resident 2.44x lower, peak@16k 2.04x lower, cache@16k 4.10x lower;
  vLLM KV capacity 4.06x (bf16) to 9.57x (AWQ + fp8 KV + bf16 state) baseline.

Remaining open items are listed at the end of §10.

## 10. Quantized cache, AWQ serving, smaller hybrids, larger capability sample (2026-12-28)

Artifacts: `experiments/results/*_capability_*.json` (capability, transformers 5.27.1) and
`experiments/results/*_vllm_*.json` (vLLM 0.36.0); logs in `experiments/logs/`. Same L40S,
seed 0, protocols as §9.

### 10.1 Qwen3.5-2B / 0.8B capability gate (n=300 MMLU-Pro, n=100 GSM8K)

| model | weights | MMLU-Pro (n=300) | GSM8K (n=100) | GSM8K trunc / non-trunc | IF (n=20) | chat FC / NLL | long-ctx 4k FC / NLL | long-ctx 16k FC / NLL | resident GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | bf16 | 0.4533 | 0.90 | 6 / 0.9468 | 0.95 | 0.4375 / 13.936 | 0.875 / 12.326 | 0.875 / 11.594 | 8.102 |
| Qwen3.5-2B | bf16 | 0.3133 | 0.75 | 17 / 0.8434 | 0.90 | 0.4375 / 10.423 | 0.875 / 4.643 | 0.875 / 5.013 | 3.764 |
| Qwen3.5-0.8B | bf16 | 0.1733 | 0.51 | 14 / 0.5814 | 0.70 | 0.50 / 9.938 | 1.00 / 5.244 | 1.00 / 5.412 | 1.530 |

Both smaller hybrids **fail the capability gate**: MMLU-Pro is 14.0 points (2B) and 28.0 points
(0.8B) below the baseline, GSM8K raw accuracy 15 / 39 points lower, and IF 0.90 / 0.70 vs 0.95.
They still show the hybrid's low long-context NLL and pass the synthetic retention probes
(8-fact forced choice is near ceiling for all models). Conclusion: **Qwen3.5-4B is the minimum
hybrid size that passes the capability gate on this suite.**

### 10.2 AWQ 4-bit checkpoint (cyankiwi/Qwen3.5-4B-AWQ-4bit), HF transformers 5.27.1

The checkpoint is compressed-tensors `pack-quantized` (W4A16, group size 32, symmetric) with
`ignore` entries written against the VLM module prefix (`model.language_model.*`).
`AutoModelForCausalLM` resolves Qwen3.5 to the text-only class whose modules live under
`model.*`, so the ignore paths did not match and `linear_attn.in_proj_a/b` were expected as
packed weights (load report: `in_proj_a.weight UNEXPECTED`, `weight_packed MISSING`; forward
raised `size of tensor a (0) must match tensor b (80)`). `load_text_lm(..., "awq")` now mirrors
the ignore paths to the `model.*` prefix (`src/plastic_core/backbone/hf_loader.py`); the model
then loads cleanly (`Decompressing model 200/200`) and runs. This only changes which modules
stay unquantized; quantization math is unchanged.

| model | weights | MMLU-Pro (n=300) | GSM8K (n=100) | GSM8K trunc / non-trunc | IF (n=20) | chat FC / NLL | long-ctx 4k FC / NLL | long-ctx 16k FC / NLL | resident GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B | bf16 | 0.4533 | 0.90 | 8 / 0.9565 | 1.00 | 0.50 / 9.888 | 0.875 / 5.527 | 0.875 / 5.721 | 8.512 |
| Qwen3.5-4B | nf4 | 0.4567 | 0.90 | 11 / 0.9888 | 1.00 | 0.50 / 9.821 | 0.875 / 5.610 | 0.875 / 5.974 | 3.324 |
| Qwen3.5-4B-AWQ-4bit | awq | 0.4400 | 0.93 | 5 / 0.9579 | 1.00 | 0.625 / 9.522 | 1.00 / 3.368 | 0.875 / 3.575 | 3.287 |

AWQ passes the same gate as NF4 on this n=300 sample, with the lowest resident weight bytes
(3.287 GB) and the best synthetic retention/recall NLL; the larger paired sample below shows a
small MMLU drop vs hybrid bf16.

### 10.3 Larger capability sample (MMLU-Pro n=1000, GSM8K n=300, IF n=20, seed 0)

Sampled with `_sample_rows` at the same seed; MMLU-Pro SE drops from ~2.9% (n=300) to ~1.56%
(n=1000). Pairwise comparisons use the identical questions (paired differences, exact-item
McNemar normal approximation; 95% CI from discordant pairs).

| model | weights | MMLU-Pro (n=1000) | SE | 95% CI | GSM8K (n=300) | SE | GSM8K trunc / non-trunc | IF (n=20) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | bf16 | 0.4150 | 1.56% | ±3.05% | 0.9067 | 1.68% | 16 / 0.9507 | 0.95 |
| Qwen3.5-4B | bf16 | 0.4500 | 1.57% | ±3.08% | 0.8867 | 1.83% | 29 / 0.9742 | 1.00 |
| Qwen3.5-4B | nf4 | 0.4380 | 1.57% | ±3.08% | 0.9100 | 1.65% | 32 / 0.9888 | 1.00 |
| Qwen3.5-4B-AWQ-4bit | awq | 0.4130 | 1.56% | ±3.05% | 0.8833 | 1.85% | 30 / 0.9704 | 1.00 |

Paired differences (candidate minus reference):

| comparison | MMLU-Pro diff (95% CI) | p | GSM8K diff (95% CI) | p |
|---|---:|---:|---:|---:|
| Qwen3.5-4B bf16 − baseline | **+3.50%** (±3.05%) | 0.025 | −2.00% (±3.45%) | 0.257 |
| Qwen3.5-4B nf4 − baseline | +2.30% (±3.16%) | 0.155 | +0.33% (±3.52%) | 0.853 |
| Qwen3.5-4B awq − baseline | −0.20% (±3.07%) | 0.899 | −2.33% (±3.86%) | 0.237 |
| Qwen3.5-4B nf4 − Qwen3.5-4B bf16 | −1.20% (±2.25%) | 0.296 | +2.33% (±3.12%) | 0.144 |
| Qwen3.5-4B awq − Qwen3.5-4B bf16 | **−3.70%** (±2.21%) | 0.0011 | −0.33% (±3.27%) | 0.842 |

Findings:
- Hybrid bf16 is statistically ahead of the baseline on paired MMLU-Pro (+3.5%, p=0.025);
  GSM8K differences are within noise at n=300.
- NF4 damage vs hybrid bf16 is not resolved at this sample size (MMLU −1.2%, p=0.30;
  GSM8K +2.3%, p=0.14).
- **AWQ shows a small but significant MMLU-Pro drop vs hybrid bf16** (−3.7%, p=0.0011) while
  remaining at baseline parity (−0.2%, p=0.90). It is within the ~1-2% capability gate against
  the *baseline*, but not lossless vs its own bf16 backbone.
- GSM8K truncation at `max_new_tokens=512` is asymmetric (16 baseline vs 29-32 hybrid/AWQ);
  truncated generations count as wrong in the raw number. Non-truncated accuracies are higher
  for all hybrid/AWQ variants (0.974-0.989 vs 0.951), so raw GSM8K understates them.

### 10.4 vLLM 0.36.0 quantized cache and 4-bit serving

Same serving config as §9 (`gpu_memory_utilization=0.80`, `max_model_len=20480`, prefix
caching off, `max_num_seqs=1`, language-model-only for Qwen3.5). New runs:
`--kv-cache-dtype fp8` (Qwen3.5 bf16), `--mamba-ssm-cache-dtype bfloat16` (Qwen3.5 bf16),
`cyankiwi/Qwen3.5-4B-AWQ-4bit` (auto cache), and AWQ + fp8 KV + bfloat16 state combined.

| config | KV token capacity | vs baseline | block size / blocks | model load GiB | prefill tok/s @1k / 4k / 8k / 16k | decode tok/s @1k / 4k / 8k / 16k |
|---|---:|---:|---|---:|---|---|
| Qwen3-4B-Instruct-2507 bf16 | 192,256 | 1.00x | 64 / 3004 | 7.64 | 22,488 / 22,565 / 19,330 / 15,221 | 79.7 / 75.5 / 70.9 / 61.3 |
| Qwen3.5-4B bf16 (auto) | 780,340 | 4.06x | 576 / 1486 | 7.92 | 20,783 / 22,949 / 21,532 / 19,791 | 78.9 / 77.8 / 76.3 / 74.2 |
| Qwen3.5-4B bf16 + fp8 KV | 1,463,389 | 7.61x | 1088 / 1572 | 7.92 | 20,467 / 22,649 / 21,034 / 18,976 | 80.5 / 78.7 / 77.9 / 76.3 |
| Qwen3.5-4B bf16 + bf16 state | 817,671 | 4.25x | 320 / 2675 | 7.92 | 20,468 / 22,850 / 21,359 / 19,654 | 80.3 / 78.7 / 77.7 / 74.0 |
| Qwen3.5-4B-AWQ-4bit (auto) | 920,024 | 4.79x | 576 / 1752 | 3.20 | 23,535 / 23,660 / 22,097 / 20,684 | 167.7 / 163.0 / 160.3 / 141.5 |
| AWQ + fp8 KV + bf16 state | **1,838,998** | **9.57x** | 576 / 3502 | 3.21 | 22,718 / 22,846 / 21,361 / 19,597 | **171.5 / 168.5 / 163.9 / 162.1** |

- **fp8 KV** (Qwen3.5 bf16): KV capacity 780,340 -> 1,463,389 (1.88x over hybrid bf16; 7.61x
  baseline). Not a full 2x because the hybrid block size grew 576 -> 1088 to match the fp32
  mamba page (padding 3.82%); attention KV bytes per token halve, but the fixed recurrent page
  is now the constraint. Speed unchanged (decode +1-3% vs hybrid bf16; prefill -4% at 16k).
  First token " task" matches bf16.
- **bfloat16 recurrent state**: capacity 780,340 -> 817,671 (+4.8%; smaller mamba page lets
  more blocks fit); speed identical (decode 74.0 vs 74.2 at 16k). Fixed state halves
  (51.9 -> ~26.7 MB projected; conv stays bf16).
- **AWQ 4-bit serving**: model load 7.92 -> 3.20 GiB, KV capacity 920,024 (+17.9% over hybrid
  bf16), decode **2.1-2.3x** baseline across all lengths (163.0 vs 75.5 tok/s at 4k), prefill
  +3-14%. Marlin W4A16 kernels (`MarlinLinearKernel` for 128 linears; embeddings/`in_proj_ba`
  stay bf16). First token " task" matches bf16.
- **Full stack (AWQ + fp8 KV + bf16 state)**: KV capacity 1,838,998 tokens (9.57x baseline,
  2.36x hybrid bf16), concurrency 89.79x at 20,480 tokens/request, decode 162-172 tok/s
  (2.15-2.64x baseline; 2.1-2.2x hybrid bf16), prefill +1% at 1-4k and +29% at 16k vs baseline.

**int8 / fp8 recurrent state is not available for Qwen3.5 Gated DeltaNet in vLLM 0.36.**
`--mamba-ssm-cache-dtype int8` with the default Triton decode backend fails config validation
(`not supported by the triton Mamba decode backend (supported: auto, float32, float16,
bfloat16)`); with `--mamba-backend flashinfer --use-replayssm` it passes config validation but
model construction raises `ValueError: --mamba-ssm-cache-dtype int8 is supported only for
Mamba2 layers` (`experiments/logs/vllm_mamba_int8_triton.log` and
`vllm_mamba_int8_flashinfer.log`). Supported GDN state dtypes in
vLLM 0.36 are float32/float16/bfloat16; bfloat16 is measured above. Runtime 4-bit KV is
measured in §11.4 (`int4_per_token_head` in vLLM 0.36; 8-bit GDN state with error feedback
is only measured in the HF custom-cache probe, not in production serving).

### Remaining open items (superseded by §11)

- Runtime 4-bit KV: measured in §11.4 (`int4_per_token_head` in vLLM 0.36 + HF custom
  cache probe); 8-bit GDN recurrent state still unsupported in vLLM 0.36 (§11.4).
- GPTQ weight quantization (only NF4 and AWQ measured).
- Long-context 32k/64k measurement + serving config doc: §11.3 and
  `docs/serving_config.md`.
- Repeated-seed capability runs: §11.1 (seeds 0/1/2).

## 11. Final validation gate: multi-seed capability, official retention slice, long context, stretch (2026-12-28)

Artifacts: `experiments/results/*_capability_*_s{0,1,2}.json` and
`capability_multiseed_summary.json` (`experiments/analyze_capability_multiseed.py`);
`official_retention_hybrid.json` (`experiments/official_retention_hybrid.py`);
`*_vllm_*.json` and `vllm_kv_dtype_probe.json` (`experiments/vllm_probe.py`);
`hf_cache_api_probe.json` (`experiments/hf_quant_cache_probe.py`);
`bb7b63661d30_hf_quant_cache_bench.json` (`experiments/hf_quant_cache_bench.py`);
logs in `experiments/logs/`. Same L40S; capability/retention in transformers 5.27.1,
serving in vLLM 0.36.0.

### 11.1 Multi-seed capability (MMLU-Pro n=1000, GSM8K n=300; seeds 0, 1, 2)

Each seed samples a fresh 1000-question MMLU-Pro and 300-question GSM8K subset; all four
configs use the identical sampled items within a seed, so comparisons are paired. Pairwise
stats use the exact-item McNemar normal approximation; the pooled rows sum discordant pairs
over all seed-items (n=3000 MMLU-Pro / n=900 GSM8K; 2758 distinct MMLU-Pro questions and
722 distinct GSM8K questions, i.e. 242 / 178 repeated occurrences across seeds; per-seed
rows are listed in `capability_multiseed_summary.json`).

| model | weights | MMLU-Pro mean ± std | per-seed MMLU | GSM8K mean ± std | GSM8K trunc / non-trunc |
|---|---:|---:|---|---:|---|
| Qwen3-4B-Instruct-2507 | bf16 | 0.4300 ± 0.0243 | 0.415 / 0.417 / 0.458 | 0.8978 ± 0.0102 | 16-20 / 0.940-0.951 |
| Qwen3.5-4B | bf16 | 0.4470 ± 0.0157 | 0.450 / 0.430 / 0.461 | 0.8744 ± 0.0158 | 29-33 / 0.948-0.974 |
| Qwen3.5-4B | nf4 | 0.4313 ± 0.0061 | 0.438 / 0.426 / 0.430 | 0.8844 ± 0.0227* | 30-32 / 0.944-0.989 |

\* *Reconciliation with shipped `capability_multiseed_summary.json`:* The table above reports the matched all-512-token-cap 3-seed run (`0.9100 / 0.8667 / 0.8767`, mean `0.8844 ± 0.0227`, pooled diff `−1.33%` vs baseline `p=0.235`, `+1.00%` vs bf16 `p=0.340`). When `capability_multiseed_summary.json` was regenerated after §12.3, the analyzer selected the seed-0 `max_new_tokens=1024` NF4 rerun (`0.9533`, 9 truncated) alongside seeds 1–2 at 512 cap (`0.8667 / 0.8767`), giving mean `0.8989 ± 0.0474` (`nf4 − baseline: +0.11%, p=0.919`; `nf4 − bf16: +2.44%, p=0.020`). Both confirm NF4 passes the GSM8K gate.
| Qwen3.5-4B-AWQ-4bit | awq | 0.4073 ± 0.0074 | 0.413 / 0.399 / 0.410 | 0.8700 ± 0.0115 | 30-39 / 0.963-0.970 |

Paired differences (candidate minus reference), pooled over seeds:

| comparison | MMLU-Pro diff (95% CI) | p | GSM8K diff (95% CI) | p |
|---|---:|---:|---:|---:|
| bf16 − baseline | +1.70% (±1.78%) | 0.061 | −2.33% (±2.12%) | 0.031 |
| nf4 − baseline | +0.13% (±1.81%) | 0.885 | −1.33% (±2.20%) | 0.235 |
| awq − baseline | **−2.27%** (±1.81%) | 0.014 | **−2.78%** (±2.22%) | 0.015 |
| nf4 − bf16 | **−1.57%** (±1.30%) | 0.018 | +1.00% (±2.05%) | 0.340 |
| awq − bf16 | **−3.97%** (±1.23%) | <0.0001 | −0.44% (±1.90%) | 0.646 |

Per-seed MMLU-Pro diffs (candidate − baseline): bf16 +3.50/+1.30/+0.30%; nf4
+2.30/+0.90/−2.80%; awq −0.20/−1.80/−4.80%. The seed-0 AWQ "parity" (−0.20%) does not hold
across seeds: baseline seed 2 drew a high sample (0.458) while AWQ stayed near 0.41.

**Verdicts against the ~1-2% capability gate:**
- **NF4 vs baseline: PASS.** MMLU-Pro +0.13% (±1.81%, p=0.885) and GSM8K −1.33% (±2.20%,
  p=0.235), both within the gate. Against hybrid bf16: MMLU −1.57% (±1.30%, p=0.018) —
  small but statistically significant drop, within the 2% point gate; GSM8K +1.00%
  (p=0.340).
- **AWQ vs baseline: FAILS the ~1-2% gate on both tasks** (MMLU −2.27%, p=0.014; GSM8K
  −2.78%, p=0.015) and is clearly below hybrid bf16 on MMLU (−3.97%, p<0.0001; GSM8K
  −0.44%, p=0.646). Documented as a serving tradeoff, not a lossless weight format: AWQ
  gives 3.20 GiB vLLM load, 2.1-2.6x decode, and the highest KV capacity when combined with
  fp8/int4 KV. GSM8K raw deficits are driven by asymmetric truncation at
  `max_new_tokens=512` (AWQ 30-39/300 truncated vs baseline 16-20/300; non-truncated
  accuracies 0.963-0.970 vs 0.940-0.951), but the MMLU drop is real.
- **Hybrid bf16 vs baseline: PASS on MMLU-Pro** (+1.70%, p=0.061; per-seed +3.5/+1.3/+0.3%)
  and **documented per-task boundary on raw GSM8K** (−2.33%, p=0.031, driven by truncation
  rate 29-33 vs 16-20; non-truncated accuracy 0.948-0.974 vs 0.940-0.951).
- Recipe implication: use **NF4** for capability-first HF/offline runs; use **AWQ** only
  where serving speed/memory outweighs ~2-4% MMLU-Pro.

### 11.2 Official retention slice (LoCoMo + MemoryAgentBench, seed 0)

`experiments/official_retention_hybrid.py` follows `m1_official_slice.py` for data and
scoring (LoCoMo first conversation, sessions 1-4, 4 questions spanning categories 1-4,
official prompt/canonicalization/F1 scoring; MemoryAgentBench `factconsolidation_sh_6k`
row, 2 questions, official memorize/query templates and `metrics_summarization`
`substring_exact_match`) and `retention_hybrid.py` for the SuRe replay LoRA (rank 4,
alpha 8, q_proj/v_proj, AdamW lr 5e-4, 30 steps/episode; LoCoMo batch 4 turn items, MAB
batch 1 ~4k-token chunk item with gradient checkpointing; bf16 backbones, transformers
5.27.1). Conditions: base model with full context (`static`), SuRe LoRA with full context
(`sure_replay`), and question-only probes (`noctx`) for both.

| model | condition | LoCoMo score / full NLL | LoCoMo no-ctx score / NLL | MAB substring EM / full NLL | MAB no-ctx EM / NLL |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-4B | static | 0.722 / 1.998 | 0.000 / 3.452 | 1.00 / 0.077 | 0.00 / 4.599 |
| Qwen3.5-4B | sure_replay | 0.321 / 2.146 | 0.321 / 3.154 | 0.00 / 1.408 | 0.00 / 4.264 |
| Qwen3-4B-Instruct-2507 | static | 0.566 / 5.194 | 0.091 / 6.393 | 0.50 / 1.703 | 0.00 / 8.397 |
| Qwen3-4B-Instruct-2507 | sure_replay | 0.427 / 4.473 | 0.000 / 6.867 | 0.50 / 2.548 | 0.00 / 6.262 |

Adapter overhead: Qwen3.5-4B 16 modules / 458,752 params / **0.92 MB** bf16 (resident
8.412 -> 8.414 GB); Qwen3-4B baseline 72 modules / 1,474,560 params / 2.95 MB (8.045 ->
8.054 GB). Baseline static LoCoMo 0.566 and MAB 0.50 match `m1_official_slice.json`
exactly (protocol cross-check).

Scope and findings (honest scope: one LoCoMo conversation / 4 questions and one MAB row /
2 questions, single seed 0, bf16):
- Static full-context Qwen3.5-4B beats the baseline on both slices: LoCoMo 0.722 vs 0.566
  (value NLL 1.998 vs 5.194), MAB 1.00 vs 0.50 (value NLL 0.077 vs 1.703).
- **SuRe replay LoRA degrades full-context accuracy** (LoCoMo 0.722 -> 0.321; MAB 1.00 ->
  0.00) while improving no-context LoCoMo score (0.000 -> 0.321) and no-context value NLL
  slightly (LoCoMo 3.452 -> 3.154; MAB 4.599 -> 4.264). The synthetic 16-fact parity does
  not transfer to full-context official slices; do not enable SuRe replay LoRA by default
  for long-context QA.
- Not compared against the official delta-Mem adapter on Qwen3.5 (delta-Mem is Qwen3-4B
  only; `m1_official_slice.json`: LoCoMo static 0.566 -> delta-Mem 0.667, no-context 0.0;
  MAB 0.5 / 0.5 / 0.0).

### 11.3 Long-context serving (32k/64k) and serving config doc

Config doc: `docs/serving_config.md` (fuses the locked recipe + launch command).
L40S, `gpu_memory_utilization=0.80`, `max_model_len=66560`,
`max_num_batched_tokens=66560`, contexts 32768/65536:

| config | KV tokens | 32k prefill / decode | 64k prefill / decode |
|---|---:|---:|---:|
| Qwen3-4B-Instruct-2507 bf16 | 168,256 | 10,885 / 49.8 | 6,970 / 36.3 |
| Qwen3.5-4B bf16 | 727,126 (4.32x) | 17,048 / 69.5 | 14,219 / 53.6 |
| AWQ + fp8 KV + bf16 state | 1,750,695 (10.41x) | 17,365 / 155.4 | 14,103 / 119.6 |

Capacity is slightly lower than the `max_model_len=20480` rows (780,340 / 1,838,998)
because the larger `max_model_len` reservation leaves less of the 80% budget for KV blocks.
Decode at 64k: hybrid bf16 +47.6% vs baseline; locked AWQ stack **3.29x** baseline
(119.6 vs 36.3 tok/s). Prefill at 64k: +104% / +102%. Concurrency at 64k tokens/request:
26.3x (locked stack) vs 2.53x baseline.

### 11.4 Stretch: int8/int4 KV in vLLM and HF custom quantized hybrid cache

`experiments/results/vllm_kv_dtype_probe.json` shows vLLM 0.36 registers
`int4_per_token_head`, `int8_per_token_head`, `fp8_per_token_head` as KV-cache dtypes
(`vllm/config/cache.py`; accepted by the Triton attention backend). Both int8 and int4
per-token-head KV ran on Qwen3.5-4B (max_model_len 20480, 0.80 GPU):

| config | KV tokens | vs baseline | block / blocks | prefill @1k/4k/8k/16k | decode @1k/4k/8k/16k |
|---|---:|---:|---|---|---|
| bf16 + int8_per_token_head KV | 1,441,978 | 7.50x | 1088 / 1549 | 19,858 / 21,125 / 18,807 / 15,677 | 79.6 / 78.6 / 76.9 / 75.9 |
| bf16 + int4_per_token_head KV | 2,553,698 | 13.28x | 2048 / 1621 | 19,389 / 20,258 / 17,610 / 14,992 | 78.6 / 77.4 / 75.6 / 74.1 |
| AWQ + int4_per_token_head KV + bf16 state | 3,349,410 | 17.42x | 1088 / 3598 | 21,065 / 20,348 / 17,595 / 15,062 | 165.7 / 158.7 / 155.3 / 147.6 |

First token on the anchor prompt is " task" (matches bf16) for all three. Block sizes grow
to keep attention pages >= mamba pages (1088 / 2048), so capacity gains are not a clean
2x/4x of attention KV. **Note (superseded by §12.3):** in this §11.4 serving-speed run,
capability accuracy of int8/int4 KV was not yet measured; it was subsequently measured on
the full capability suite in §12.3 (neutral on Qwen3.5-4B; int4 KV fails on Granite 4.0
hybrid). vLLM 0.36 still rejects int8/fp8 GDN recurrent state
(§10.4), so 8-bit state is not available in production serving.

HF custom quantized hybrid cache (`experiments/hf_quant_cache_bench.py`,
`bb7b63661d30_hf_quant_cache_bench.json`): transformers 5.27.1 `QuantizedCache` rejects
Qwen3.5 (`invalid layer types: {'linear_attention'}`; `hf_cache_api_probe.json`), so the
probe composes the public cache-layer API: `Int4KVLayer(QuantizedLayer)` packs group-wise
symmetric int4 keys/values (group 64 along head_dim, fp32 scales, 128-token bf16 residual)
and `Int8StateLayer(LinearAttentionLayer)` stores the GDN recurrent state as per-tensor
int8 + fp32 scale with an int8 error-feedback buffer; conv state stays bf16. 1024-token
prompt, 64-token teacher-forced continuation, 8 greedy steps, L40S:

| cache | KV / recurrent state | cache @1k | cache @4k | vs default @4k | continuation NLL | greedy match |
|---|---|---:|---:|---:|---:|---:|
| default hybrid | bf16 KV + fp32 state | 85.5 MB | 186.1 MB | 1.00x | 0.00846 | 1.00 |
| 4-bit KV + bf16 state | int4 KV + bf16 state | 36.2 MB | 64.5 MB | 2.89x smaller | 0.00822 | 1.00 |
| 4-bit KV + 8-bit state + EF | int4 KV + int8 state + int8 err | 36.2 MB | 64.5 MB | 2.89x smaller | 0.06049 | 1.00 |

- **Runtime 4-bit KV (HF):** attention KV bytes 134.2 MB -> 37.7 MB at 4k (3.56x smaller;
  includes 4.2 MB scales), total cache 2.89x smaller including fixed state. Greedy tokens
  match the bf16 cache; NLL unchanged within noise (0.0082 vs 0.0085) on this continuation.
- **8-bit GDN state with error feedback:** int8 state (12.6 MB) + int8 error buffer
  (12.6 MB) = 25.2 MB, exactly the bf16-state footprint (25.2 MB), so it gives **no memory
  advantage over bf16 state** and has higher NLL (0.0605 vs 0.0082). 8-bit state without
  error feedback (12.6 MB, 4x below fp32) is measured in §12.6 (`afac6db14794_hf_quant_cache_bench.json`). The earlier run
  `0b44dea8032c` had the bf16-state variant mislabeled `int4_kv_fp32_state`; numbers are
  identical and labels are corrected in `bb7b63661d30_hf_quant_cache_bench.json` and `afac6db14794_hf_quant_cache_bench.json`.

### 11.5 Remaining open items (status updated in §12)

- KV-cache quantization accuracy: measured in §12.3 (fp8 / int8 / int4 all accuracy-neutral
  on the Qwen3.5 seed-0 serving-path suite).
- GPTQ weight quantization (only NF4 and AWQ measured).
- 8-bit GDN recurrent state in production serving (vLLM 0.36 rejects int8/fp8 GDN state);
  HF 8-bit state without error feedback measured in §12.6.
- SuRe replay LoRA on official slices: gentler schedule measured in §12.5 (preserves
  full-context accuracy; no no-context gain).
- Official retention slice is single-seed, 4 LoCoMo questions + 2 MAB questions; multi-seed
  and larger slices unmeasured.
- Energy (RAPL) estimate for the locked recipe.

## 12. Cross-family validation (Granite 4.0 pair) and Qwen3.5 shrink fixes (2026-12-28)

Artifacts: `experiments/results/*_capability_ibm-granite_*.json`,
`granite_multiseed_summary.json` (`experiments/analyze_granite_multiseed.py`);
`*_mem_profile_hf.json` for Granite; `*_vllm_ibm-granite_*.json` (vLLM bench);
`official_retention_granite.json`; `*_vllm_capability_*.json`
(`experiments/vllm_capability_eval.py`); `*_vllm_speed_*.json`
(`experiments/vllm_speed_extras.py`); `official_retention_hybrid_sure_gentle.json`;
`*_hf_quant_cache_bench.json`; `fix_summary.json` (`experiments/analyze_fix_summary.py`).
Logs in `experiments/logs/`. Same L40S; HF harness transformers 5.27.1, serving vLLM 0.36.0.
GSM8K uses `max_new_tokens=1024` everywhere in this section (the 512-token cap in §11.1
truncated 16-33/300 generations; at 1024 truncation is 0-11/300).

### 12.1 Granite 4.0 pair: dense vs hybrid (Apache 2.0, 3B)

Configs: `ibm-granite/granite-4.0-micro` (dense, 40 full-attention layers, hidden 2560,
RoPE) and `ibm-granite/granite-4.0-h-micro` (hybrid, 4 full-attention + 36 Mamba-2 layers,
hidden 2048, NoPE attention). Both resolve to `GraniteMoeHybridForCausalLM` in
transformers 5.27.1; vLLM 0.36 serves both (4 FLASH_ATTN layers + 36 Mamba-2 layers for the
hybrid). The memory harness now supports Mamba-2 configs (`mamba`/`attention` aliases,
`mamba_*` fields; `tests/test_memory.py` 23 passed).

Memory (HF harness, 1k/4k/8k/16k, `USE_HUB_KERNELS=NO`; measured KV slope = analytic):

| model | weights | KV B/token | fixed state MB | cache@16k MB | resident GB | peak@16k GB | anchor NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| granite-4.0-micro | bf16 | 81,920 | 0.0 | 1,342.2 | 6.806 | 9.562 | 0.8552 |
| granite-4.0-micro | nf4 | 81,920 | 0.0 | 1,342.2 | 2.285 | 5.041 | 0.9039 |
| granite-4.0-h-micro | bf16 | 8,192 | 76.8 | 211.0 | 6.411 | 14.112 | 0.8643 |
| granite-4.0-h-micro | nf4 | 8,192 | 76.8 | 211.0 | 2.114 | 9.817 | 0.8789 |

- Hybrid KV is **10x smaller per token** (8,192 vs 81,920 B/token; 4 attention layers x 8 KV
  heads x 64 dim x 2 B x 2) and cache@16k is **6.36x smaller** (211.0 vs 1,342.2 MB);
  fixed Mamba-2 state is 76.8 MB (75.5 MB fp32 recurrent + 1.25 MB conv).
- NF4 resident: hybrid 6.411 -> 2.114 GB (**3.03x**); dense 6.806 -> 2.285 GB (**2.98x**).
- Hybrid peak@16k is higher than dense in this HF harness (14.1 vs 9.6 GB bf16; 9.8 vs
  5.0 GB NF4) because `mamba_ssm`/`causal_conv1d` are not installed and the reference
  PyTorch Mamba-2 path allocates a large workspace; production vLLM kernels are in §12.2.

Capability (HF harness, MMLU-Pro n=1000, GSM8K n=300 max_new=1024, IF n=20, chat retention,
4k/16k recall; seeds 0/1/2, paired):

| model | weights | MMLU-Pro mean ± std | GSM8K mean ± std | IF | chat | recall 4k | recall 16k |
|---|---:|---:|---:|---:|---:|---:|---:|
| granite-4.0-micro | bf16 | 0.3107 ± 0.0093 | 0.8600 ± 0.0120 | 0.850 | 0.500 | 0.875 | 0.875 |
| granite-4.0-micro | nf4 | 0.2873 ± 0.0167 | 0.8300 ± 0.0058 | 0.950 | 0.500 | 0.875 | 0.875 |
| granite-4.0-h-micro | bf16 | 0.3187 ± 0.0076 | 0.8644 ± 0.0139 | 0.950 | 0.500 | 0.667 | 0.667 |
| granite-4.0-h-micro | nf4 | 0.3130 ± 0.0195 | 0.8322 ± 0.0195 | 0.800 | 0.500 | 0.667 | 0.667 |

Paired differences (pooled over seeds; MMLU n=3000, GSM8K n=900, IF n=60):

| comparison | MMLU-Pro diff (95% CI) | p | GSM8K diff (95% CI) | p | IF diff (95% CI) | p |
|---|---:|---:|---:|---:|---:|---:|
| hybrid bf16 − dense bf16 | +0.80% (±1.71%) | 0.359 | +0.44% (±2.22%) | 0.695 | +10.0% (±11.0%) | 0.083 |
| hybrid NF4 − hybrid bf16 | −0.57% (±1.23%) | 0.368 | **−3.22%** (±2.16%) | 0.0036 | **−15.0%** (±9.0%) | 0.0027 |
| dense NF4 − dense bf16 | **−2.33%** (±1.23%) | 0.0002 | **−3.00%** (±2.14%) | 0.0061 | +10.0% (±7.6%) | 0.014 |

**Granite verdicts (bf16/NF4):**
- **Hybrid vs dense bf16: capability parity on MMLU/GSM8K/IF**, but **long-context recall
  under the default system prompt is lower**: 0.667 vs 0.875 at both 4k and 16k (bf16 and
  NF4 identical, so not a quantization effect). **Prompt probe (seed 0):** with a
  retrieval-focused system prompt ("You are a careful assistant with perfect recall of the
  provided document. When asked about a record, search the entire document and answer with
  the exact value recorded."), hybrid recall rises to **0.875 at 4k and 16k** — equal to
  dense Granite (0.875/0.875 unchanged) and Qwen3.5-4B (1.00/0.875 under the same prompt).
  The hybrid recall gap is therefore prompt-sensitive rather than a hard architecture
  ceiling (`aba1e6b12ab1`, `9bedb00b2f27`, `73e76210daf5`; `--long-ctx-system-prompt` in
  `capability_eval.py`).
- **NF4 fails the ~1-2% shrink gate on Granite**: hybrid NF4 loses GSM8K (−3.22%, p=0.0036)
  and IF (−15%, p=0.0027) while MMLU passes; dense NF4 loses MMLU (−2.33%, p=0.0002) and
  GSM8K (−3.00%, p=0.0061). NF4 sensitivity is model-specific: Qwen3.5-4B NF4 passed the
  gate (§11.1), Granite 4.0 NF4 does not.

### 12.2 Granite vLLM serving and the FP8 fix

vLLM 0.36 dynamic FP8 weight quantization (`quantization="fp8"` on the bf16 checkpoint;
IBM publishes no FP8/AWQ checkpoint for 4.0-h-micro, only GGUF) was tested as the shrink
fix. Serving-path capability (MMLU-Pro n=1000, GSM8K n=300 max_new=1024, IF n=20; seeds
0/1/2; `vllm_capability_eval.py`):

| model | weights | KV | MMLU-Pro | GSM8K | IF | vs HF bf16 (MMLU / GSM8K / IF) |
|---|---|---|---:|---:|---:|---|
| granite-4.0-h-micro | bf16 (seed 0) | auto | 0.305 | 0.8767 | — | — |
| granite-4.0-h-micro | fp8 | auto | 0.3133 | 0.8667 | 1.000 | −0.54% / +0.23% / +5% |
| granite-4.0-h-micro | fp8 | fp8 (3 seeds) | 0.3167 | 0.8556 | 0.900 | MMLU +0.34 / GSM8K −1.11 / IF −10 pts vs fp8+auto KV |
| granite-4.0-h-micro | fp8 (seed 0) | fp8 | 0.298 | 0.8833 | — | — |
| granite-4.0-micro | bf16 (seed 0) | auto | 0.317 | 0.8767 | — | — |
| granite-4.0-micro | fp8 | auto | 0.3043 | 0.8700 | 0.925 | −0.64% / +1.00% / +7.5% |
| granite-4.0-micro | fp8 (seed 0) | fp8 | 0.314 | 0.8700 | 0.900 | — |

- **FP8 fixes the Granite NF4 failures**: hybrid GSM8K returns to bf16 level (+0.23% vs
  HF bf16; NF4 was −3.22%) and IF returns to 1.00 (NF4 was 0.80); MMLU stays within 0.6%.
  Dense FP8 also within 0.6% MMLU and +1.0% GSM8K. Weight memory at FP8 is ~2x smaller than
  bf16 (≈3.2 GB vs 6.4 GB) — less shrink than NF4 (3x) but accuracy-preserving.
  **Same-harness paired check** (vLLM bf16 vs FP8, 3 seeds): hybrid FP8 − bf16 MMLU
  −0.50% ±0.86 (p=0.257), GSM8K +1.11% ±1.77 (p=0.218); dense FP8 − bf16 MMLU −0.87%
  ±0.79 (p=0.031), GSM8K +1.11% ±1.74 (p=0.211). Both within the ~1-2% gate (vLLM bf16
  3-seed means: hybrid MMLU 0.3183 / GSM8K 0.8557, IF 0.90; dense MMLU 0.3130 / GSM8K
  0.8590, IF 0.85).
- `fp8` KV on Granite is also neutral (seed 0: 0.298/0.8833 vs 0.305/0.8767), and
  `int8_per_token_head` KV is neutral (seed 0: 0.307/0.8800/IF 0.90; paired vs bf16 MMLU
  +0.20% p=0.64, GSM8K +0.33% p=0.65). **`int4_per_token_head` KV fails on Granite hybrid**:
  MMLU 0.252 / GSM8K 0.8467 / IF 0.90 — paired vs bf16 MMLU **−5.30%** (±2.18, p<0.0001),
  GSM8K −3.00% (p=0.13). Unlike Qwen3.5 (where int4 KV was neutral), int4 KV is not safe
  on Granite; use fp8 or int8 KV.
- Long-context recall is 0.667 on hybrid under the default system prompt regardless of
  weight format; the retrieval-focused prompt probe reaches 0.875 (see §12.1).

vLLM bench (L40S, `gpu_memory_utilization=0.80`, `max_model_len=20480`):

| config | KV tokens | block / blocks | prefill @1k/4k/8k/16k | decode @1k/4k/8k/16k |
|---|---:|---|---:|---:|
| granite-4.0-micro bf16 | 364,928 | 64 / 5702 | 26,245 / 25,417 / 22,226 / 18,027 | 92.6 / 89.2 / 84.4 / 76.9 |
| granite-4.0-h-micro bf16 | 2,877,212 | 576 / 6322 | 20,893 / 28,571 / 27,105 / 25,654 | 107.7 / 97.7 / 95.3 / 88.2 |
| granite-4.0-h-micro fp8 KV | 4,892,525 | 1088 / 6689 | 26,769 / 29,216 / 27,231 / 26,032 | 103.1 / 99.5 / 101.0 / 92.6 |
| granite-4.0-h-micro fp8 weights + fp8 KV + bf16 state | **5,367,954** | 1088 / 7339 | 33,107 / 37,568 / 35,772 / 34,941 | 154.8 / 150.2 / 151.7 / 150.9 |
| granite-4.0-h-micro fp8 weights + int4 KV + bf16 state | 7,575,552 | 1920 / 7398 | 33,575 / 35,146 / 32,095 / 28,899 | 153.4 / 149.0 / 150.0 / 147.6 |

- Locked Granite stack KV capacity is **14.7x dense Granite** and **27.9x** the Qwen3-4B
  baseline (192,256 tokens); decode is 1.6x dense bf16 (150 vs 89 at 4k) and ~1.6-1.7x
  hybrid bf16.
- int4 KV raises Granite hybrid capacity to 7.58M tokens (max concurrency 369.9x at 20,480
  tokens/request) at the same speed, but **fails accuracy** (MMLU −5.30%, p<0.0001, §12.2);
  keep fp8/int8 KV.
- Granite hybrid locked stack + **n-gram speculative** (k=3, lookup_max=4, repetitive anchor
  caveat): prefill 29,451 / 35,369 / 34,504 and decode **531.3 / 541.0 / 524.7 tok/s** at
  1k/4k/16k — **3.4-3.6x** over plain locked decode (same pattern as Qwen3.5). On the
  natural (non-repetitive) prompt, however, n-gram **hurts** Granite: plain 358.7 / 210.9 /
  256.9 vs n-gram 218.3 / 156.0 / 129.7 tok/s decode at 1k/4k/16k — do not enable n-gram
  speculative for Granite hybrid.
- **ReplaySSM is not supported on Granite hybrid in vLLM 0.36**: `--use-replayssm` fails
  config validation with `--use-replayssm is not supported for architecture
  'GraniteMoeHybridForCausalLM'` (`experiments/logs/vllm_bench_granite_hybrid_replayssm.log`,
  exit 1). Only Qwen3.5's Mamba backend probe reached ReplaySSM config validation.
- 32k/64k (`max_model_len=66560`, contexts 32768/65536): dense bf16 capacity 328,640
  (64 / 5135 blocks), 32k prefill/decode 13,234/66.4, 64k 8,655/40.9; locked hybrid stack
  capacity **6,123,520** (1088 / 6532 blocks), 32k 33,082/142.7, 64k 29,045/143.3. At 64k
  that is 3.95x decode and 4.17x prefill vs the Qwen3-4B baseline (36.3/6,970) and 3.5x
  decode vs dense Granite.

### 12.3 Qwen3.5 serving-path accuracy of quantized KV and weight formats

`experiments/vllm_capability_eval.py` (vLLM 0.36; MMLU-Pro n=1000, GSM8K n=300
max_new=1024, IF n=20; seed 0 unless noted):

| config | KV | MMLU-Pro | GSM8K | GSM8K trunc | IF | paired diff vs bf16 (MMLU / GSM8K) |
|---|---|---|---:|---:|---:|---|
| Qwen3-4B-Instruct-2507 (baseline, 3 seeds) | auto | 0.4313 | 0.9267 | 5-8 | 0.950 | — |
| Qwen3.5-4B bf16 (3 seeds) | auto | 0.4453 | 0.9377 | 7-10 | 1.000 | **+1.40% (p=0.13) / +1.11% (p=0.18) vs baseline** |
| Qwen3.5-4B bf16 | fp8 | 0.453 | 0.9533 | 8 | 1.000 | +0.50% (p=0.13) / +0.33% (p=0.74) |
| Qwen3.5-4B bf16 | int8_per_token_head | 0.453 | 0.9533 | 6 | 1.000 | +0.50% (p=0.059) / +0.33% (p=0.71) |
| Qwen3.5-4B bf16 | int4_per_token_head | 0.457 | 0.9433 | 6 | 1.000 | +0.90% (p=0.18) / −0.67% (p=0.56) |
| cyankiwi AWQ-4bit | fp8 | 0.404 | 0.950 | 9 | 1.000 | −4.4% vs bf16 (seed 0) |
| axteam AWQ-4bit | fp8 | 0.421 | 0.950 | 5 | 0.950 | −2.7% vs bf16 (seed 0) |
| **QuantTrio AWQ** (3 seeds) | fp8 | **0.4457** | **0.9400** | 4-9 | 1.000 | **+0.03% (p=0.95) / +0.22% (p=0.75)** |
| QuantTrio AWQ (seed 0) | int4_per_token_head | 0.446 | 0.9400 | — | 1.000 | int4 KV accuracy-neutral on Qwen3.5 |
| Hob-forge FP8 checkpoint | auto | 0.444 | 0.9400 | 11 | 1.000 | −0.40% (p=0.47) / −1.00% (p=0.32) |
| Hob-forge FP8 checkpoint (seed 0) | fp8 | 0.447 | 0.9533 | — | 1.000 | fp8 KV within noise vs auto KV |
| Qwen3.5-4B NF4 (HF, seed 0, max_new 1024) | bf16 | 0.438 | 0.9533 | 9 | 1.000 | vs HF bf16 s0 (0.450 / 0.8867 at 512): MMLU −1.2 pts, GSM8K +6.7 pts (truncation fix) |

- **KV quantization is accuracy-neutral on the capability suite**: fp8 / int8_per_token_head
  / int4_per_token_head all within ±1% of bf16 (seed 0), so the fp8-KV locked recipe is
  validated on accuracy as well as capacity/speed. int4 KV keeps 0.9433 GSM8K at 3.27x
  hybrid-bf16 capacity. QuantTrio AWQ + int4 KV seed 0 (0.446 / 0.940 / 1.00) and
  Hob-forge FP8 + fp8 KV seed 0 (0.447 / 0.953 / 1.00) confirm the same for the final
  checkpoints.
- **Granite hybrid fp8 KV caveat**: fp8 weights + fp8 KV (3 seeds) is 0.3167 / 0.8556 /
  IF 0.900 vs fp8 weights + auto KV 0.3133 / 0.8667 / IF 1.000. The IF drop is exactly two
  deterministic cases (`count_r_strawberry` -> "1", `ok_lower_upper` -> "ok") reproduced
  across all 3 seeds; MMLU/GSM8K are within ~1 pt. int8 KV seed 0 is 0.307 / 0.880 / IF
  0.90; int4 KV fails MMLU (0.252).
- **The earlier AWQ failure was checkpoint-specific**: `QuantTrio/Qwen3.5-4B-AWQ` (data-free
  AWQ) matches hybrid bf16 across 3 paired seeds (+0.03% MMLU, +0.22% GSM8K) and has IF
  1.00; cyankiwi (-4.4%) and axteam (-2.7%) were worse. FP8 checkpoint (Hob-forge,
  block-wise e4m3, 5.65 GB) is also within gate (−0.40% MMLU, −1.00% GSM8K).
- **GSM8K truncation fix**: at max_new_tokens=1024, Qwen3.5 bf16 beats the baseline on both
  tasks (MMLU +1.40%, p=0.126; GSM8K +1.11%, p=0.181; 3 paired seeds). The §11.1
  "hybrid bf16 GSM8K −2.33% (p=0.031)" was a 512-token truncation artifact. NF4 HF at 1024
  seed 0: MMLU 0.438, GSM8K 0.9533, IF 1.00 — the NF4 GSM8K loss also disappears.

### 12.4 Qwen3.5 speed fixes: speculative decoding, FP8 checkpoint, throughput

Locked stack = `cyankiwi/Qwen3.5-4B-AWQ-4bit` + fp8 KV + bf16 state (note: live L40S `vllm_bench.py` retest showed `QuantTrio/Qwen3.5-4B-AWQ` uses `auto_awq` at 4.93 GiB load, 1,736,073 KV tokens / 9.03x, and 133.7/120.6/116.1/116.9 tok/s decode vs `cyankiwi`'s 3.21 GiB / 162-172 tok/s — keeping ~1.7 GiB more weights at 16-bit explains why QuantTrio is lossless). `vllm_speed_extras.py`, decode_steps=32, anchor prompt:

| variant | prefill @1k/4k/16k | decode @1k/4k/16k | speedup vs plain |
|---|---:|---:|---:|
| plain locked AWQ | 22,979 / 22,675 / 19,725 | 178.5 / 178.1 / 169.6 | 1.00x |
| + n-gram speculative (k=3, lookup_max=4) | 19,171 / 22,480 / 19,607 | 595.5 / 576.4 / 530.2 | **3.3x / 3.2x / 3.1x** |
| + MTP speculative (k=3, native MTP head) | 18,157 / 22,718 / 19,783 | 276.8 / 246.8 / 168.0 | 1.55x / 1.39x / 0.99x |
| Hob-forge FP8 checkpoint (no AWQ) | 21,205 / 22,138 / 19,446 | 130.3 / 127.9 / 122.8 | 0.73x vs AWQ, 1.65x vs bf16 |
| throughput: 8 concurrent prompts, 32 out tokens | — | 437.3 out tok/s @1k; 142.7 @4k | 14,432 / 18,414 total tok/s |

- **n-gram speculative** is the largest accuracy-neutral speedup (3.1-3.3x decode) but the
  benchmark anchor is repetitive, which inflates acceptance; treat as an upper bound for
  repetitive/generation-heavy traffic.
- **MTP speculative** (native Qwen3.5 MTP head, no draft weights) gives 1.55x at 1k, 1.39x
  at 4k, ~1.0x at 16k. **Draft-model speculative with `Qwen/Qwen3.5-0.8B` fails in vLLM
  0.36**: the 0.8B checkpoint resolves to `Qwen3_5MTP` and vLLM's MTP speculator raises
  `TypeError: Qwen3_5MTP.forward() missing 1 required positional argument: 'hidden_states'`.
- Throughput: 8 concurrent requests reach 437 out tok/s at 1k (142.7 at 4k) vs 178/169
  single-sequence decode; multi-tenant serving benefits.
- **Natural (non-repetitive) prompt check** (`vllm_speed_extras.py --prompt-mode natural`,
  same locked AWQ stack): plain 180.6 / 178.7 / 171.1 tok/s decode at 1k/4k/16k; n-gram
  226.9 / 303.2 / 413.0 (1.26x / 1.70x / 2.41x); MTP 189.2 / 180.5 / 147.8 (no gain;
  slower at 16k). N-gram still wins on natural text because long prompts contain more
  matching n-grams, but the speedup is smaller than the repetitive anchor; MTP is
  repetition-dependent.

### 12.5 SuRe replay schedule fix (Qwen3.5 official slice)

Adding `lora_lr`/`lora_rank` args to `official_retention_hybrid.py` allowed a gentler
schedule (5 steps/episode, lr 1e-4 vs 30 steps, lr 5e-4; same rank 4, q/v, 0.92 MB LoRA):

| schedule | LoCoMo static -> SuRe (full NLL) | LoCoMo no-ctx static -> SuRe | MAB static -> SuRe |
|---|---:|---:|---:|
| aggressive 30 steps, lr 5e-4 | 0.722 (1.998) -> 0.321 (2.146) | 0.000 -> 0.321 | 1.00 -> 0.00 |
| **gentle 5 steps, lr 1e-4** | **0.722 (1.998) -> 0.722 (1.979)** | 0.000 -> 0.000 | **1.00 -> 1.00** |

- **Gentle SuRe preserves full-context accuracy** (LoCoMo 0.722 -> 0.722, MAB 1.00 -> 1.00,
  NLL slightly lower) but gives **no no-context recall gain**; aggressive SuRe buys
  no-context recall (0 -> 0.321) at the cost of full-context accuracy. Recommendation:
  gentle schedule is safe if SuRe is kept; do not enable aggressive SuRe for long-context QA.

### 12.6 8-bit GDN recurrent state without error feedback (HF probe)

`experiments/hf_quant_cache_bench.py` (Qwen3.5-4B, 1024-token prompt, 64-token
teacher-forced continuation, 8 greedy steps):

| cache | state storage | cache @1k | cache @4k | continuation NLL | greedy match |
|---|---|---:|---:|---:|---:|
| default | bf16 KV + fp32 state | 85.5 MB | 186.1 MB | 0.00846 | 1.00 |
| int4 KV + bf16 state | bf16 state (25.2 MB) | 36.2 MB | 64.5 MB | 0.00822 | 1.00 |
| int4 KV + int8 state + EF | int8 + int8 err (25.2 MB) | 36.2 MB | 64.5 MB | 0.06049 | 1.00 |
| **int4 KV + int8 state (no EF)** | int8 only (12.6 MB) | **23.6 MB** | **51.9 MB** | 0.06530 | 1.00 |

- Dropping error feedback halves the state footprint (12.6 MB vs 25.2 MB; 4x below fp32)
  and cuts total 4k cache to 51.9 MB (3.59x below default), with NLL 0.0653 vs 0.0605 with
  EF and 0.0082 for bf16 state. Both int8-state variants remain ~7-8x worse NLL than bf16
  state on this continuation, so **8-bit GDN state is still not a quality-preserving lever**
  (per-head scales would be the next thing to try); vLLM 0.36 still rejects int8/fp8 GDN
  state, so this remains HF-only.

### 12.7 Granite official retention slice (LoCoMo 4 q + MAB 2 q, seed 0, bf16)

| model | LoCoMo static -> SuRe (full NLL) | LoCoMo no-ctx static -> SuRe | MAB static -> SuRe | LoRA modules / params / MB |
|---|---:|---:|---:|---|
| granite-4.0-h-micro (hybrid) | 0.486 (3.752) -> 0.444 (4.627) | 0.000 -> 0.083 | 0.50 -> 0.00 | 8 / 106,496 / 0.21 |
| granite-4.0-micro (dense) | 0.722 (2.440) -> **0.738 (1.759)** | 0.000 -> **0.295** | 0.00 -> 0.00 | 80 / 1,310,720 / 2.62 |

- Dense Granite beats hybrid on LoCoMo (0.722 vs 0.486) and MAB (0.00 vs 0.50 — MAB static
  is 0.5 hybrid vs 0.0 dense, mixed). On dense Granite, aggressive SuRe replay **improves**
  both full-context LoCoMo and no-context recall — opposite to Qwen3.5 and Granite hybrid,
  where it degrades full-context. SuRe is therefore model-dependent, not a universal add-on.

### 12.8 Recommended recipe updates (from §12)

- **Qwen3.5-4B serving**: swap `cyankiwi/Qwen3.5-4B-AWQ-4bit` for
  `QuantTrio/Qwen3.5-4B-AWQ` (lossless vs bf16 on 3 paired seeds: +0.03% MMLU, +0.22%
  GSM8K) or `Hob-forge/Qwen3.5-4B-FP8` (5.65 GB, −0.4% MMLU, −1.0% GSM8K, 130 tok/s); keep
  fp8 KV (accuracy-neutral on the capability suite; int4 KV is also neutral on Qwen3.5,
  seed 0); bf16 state; enable MTP (1.55x/1.39x at 1k/4k on the anchor; no gain on natural
  prompts) or n-gram speculative decoding (up to 3.3x repetitive; 1.26x/1.70x/2.41x on
  natural prompts at 1k/4k/16k); use gentle SuRe (5 steps, lr 1e-4) if retention
  consolidation is needed; fix GSM8K evals to max_new=1024.
- **Granite 4.0 serving**: hybrid `granite-4.0-h-micro` + vLLM dynamic FP8 weights + fp8 KV
  + bf16 state passes the capability gate (MMLU −0.54%, GSM8K +0.23%, IF 1.00 vs bf16),
  gives 5.37M KV tokens (14.7x dense, 27.9x Qwen3-4B baseline), 150-155 tok/s decode, and
  29k/143 tok/s prefill/decode at 64k; n-gram speculative reaches 525-541 tok/s decode
  (3.4-3.6x) on the repetitive anchor only — on natural prompts n-gram is slower
  (218/156/130 vs plain 359/211/257), so do not enable it for Granite hybrid. Long-context
  recall under the default prompt is 0.667 vs dense 0.875, but a retrieval-focused system
  prompt brings the hybrid to 0.875 (seed-0 probe) — use that prompt for recall-critical
  evaluations. NF4 is not recommended on Granite (GSM8K/MMLU fail); fp8 KV is MMLU/GSM8K
  neutral but drops IF to 0.90 (2 deterministic cases, 3 seeds); int8 KV is similar (0.90);
  **int4 KV is not** (MMLU −5.30% on hybrid). ReplaySSM is unsupported on Granite in
  vLLM 0.36.
- **Cross-family conclusion**: the hybrid-cache shrink and fp8-KV/weight recipe generalize
  to a non-Qwen family, but (a) NF4 sensitivity is model-specific (Granite NF4 fails where
  Qwen3.5 NF4 passed), (b) hybrid long-context recall is prompt-sensitive (Granite 4
  attention/NoPE needs a retrieval-focused system prompt to reach 0.875, parity with dense
  and Qwen3.5), and (c) SuRe replay effects are model-dependent (helps dense Granite, harms
  Granite hybrid and Qwen3.5 at the aggressive schedule; gentle preserves Qwen3.5).

### 12.9 Pure-RAM estimates (not measured; local-cpu-host follow-up)

No CPU/DRAM run has been done; all measured numbers are L40S VRAM. Pure-RAM capacity
estimates below use measured resident weights + measured cache bytes/token + measured fixed
state + ~0.5-1 GB runtime/activation headroom (estimates only, not measurements):

| model / config | weights | RAM @16k | RAM @64k |
|---|---:|---:|---:|
| Qwen3.5-4B bf16 | 8.51 GB | ~9.6-10.1 GB | ~11.2-11.7 GB |
| Qwen3.5-4B NF4 | 3.32 GB | ~4.4-4.9 GB | ~6.0-6.5 GB |
| Qwen3.5-4B AWQ + fp8 KV + bf16 state | 3.29 GB | ~4.1-4.6 GB | ~4.9-5.4 GB |
| Qwen3.5-4B FP8 weights + fp8 KV | ~5.65 GB | ~6.5-7.0 GB | ~7.3-7.8 GB |
| Qwen3-4B-Instruct-2507 bf16 baseline | 8.10 GB | ~10.5-11.0 GB | ~17.9-18.4 GB |
| Granite-4.0-h-micro hybrid bf16 | 6.41 GB | ~7.0-7.5 GB | ~7.5-8.0 GB |
| Granite-4.0-h-micro hybrid FP8 + fp8 KV + bf16 state | ~3.3 GB | ~3.8-4.3 GB | ~4.1-4.6 GB |
| Granite-4.0-micro dense bf16 | 6.81 GB | ~8.7-9.2 GB | ~12.7-13.2 GB |
| Granite-4.0-micro dense FP8 + fp8 KV | ~3.4 GB | ~6.6-7.1 GB | ~9.9-10.4 GB |

local-cpu-host (ThinkPad E590, i5-8265U, 8 threads, 15 GB RAM / ~14 GB available, 180 GB free,
python3 present, no llama.cpp installed): shrunk Qwen3.5-4B (NF4 / AWQ+fp8 KV) and both
shrunk Granite models fit comfortably; bf16 Qwen3.5-4B and bf16 Granite fit at 16k but
Qwen3-4B baseline at 64k (~18 GB) does not fit without swap. CPU speed is unmeasured;
bitsandbytes NF4 is CUDA-oriented (slow on CPU) — for CPU use prefer GGUF (official for
Granite 4.0-h-micro/micro; community GGUF for Qwen3.5) via llama.cpp, or a transformers
CPU smoke test. 

### 12.10 local-cpu-host GGUF vs our shrunk models (measured, 2026-12-28)

Measured on local-cpu-host (ThinkPad E590, i5-8265U 4 cores/8 threads, 15 GB RAM, upstream
llama.cpp build with Granite hybrid + Qwen3.5 support; `--jinja`, `-ngl 0`, `-t 4`,
`--no-warmup`; GGUFs in `~/models/`; JSONs in `experiments/results/gguf_*.json`;
protocol = `experiments/local_gguf_eval.py`, same seed-0 subset as the Modal gate:
MMLU-Pro 30 rows, GSM8K 5 rows at `max_new=1024`, IF 20 cases, 1024-token recall with the
retrieval-focused system prompt, 2 probes, generation scoring; anchor 355-token prompt +
16 generated tokens). `n=30/5` is small and only for apples-to-apples local comparison;
full model quality remains the n=1000/300 Modal numbers in §12.3.

**Community / external GGUF shrinks (local-cpu-host, llama.cpp CPU):**

| model | file | MMLU-Pro (30) | GSM8K (5) | IF (20) | Recall@1024 (2) | prefill / decode tok/s | clean `--parallel 1` RSS: load → anchor → 1k prompt |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B `Q4_K_M` (Unsloth) | 2.6 GB | 12/30 (0.400) | 5/5 (1.00) | 20/20 (1.00) | 2/2 (1.00) | 25.8 / 7.43 | 4.21 → 4.30 → 4.34 GB |
| Granite 4.0-h-micro `UD-Q4_K_XL` | 1.9 GB | 4/30 (0.133) | 3/5 (0.60) | 17/20 (0.85) | 2/2 (1.00) | 37.9 / 10.49 | 3.24 → 3.44 → 3.44 GB |
| Nemotron 3 Nano 4B `Q4_K_M` | 2.7 GB | 8/30 (0.267) | 4/5 (0.80) | 19/20 (0.95) | 2/2 (1.00) | 17.4 / 6.79 | 3.42 → 3.65 → 3.69 GB |
| MiniCPM5-2B `Q4_K_M` | 1.5 GB | 6/30 (0.200) | 4/5 (0.80) | 19/20 (0.95) | 2/2 (1.00) | 48.6 / 13.34 | 2.63 → 2.66 → 2.67 GB |

Clean 1k-token prompt probes all peak under 4.4 GB (fit a 9 GB RAM target with headroom).
The full eval JSON peak RSS was higher for Qwen3.5 (10.43 GB with `--parallel 1`, not
reproduced by the 1k-prompt probe; likely long GSM8K generation buffers) and for
Granite/Nemotron the 10.5-12.2 GB JSON peaks were recorded before adding `--parallel 1`
(default 4 slots). Do not quote those eval peaks as minimum RAM; do verify long-generation
memory if a hard 9 GB cap matters.

**Full `llama-bench` (4 threads, r=1, 512-token prefill / 128-token decode):**

| model | file size | params | pp512 tok/s | tg128 tok/s |
|---|---:|---:|---:|---:|
| Granite 4.0-h-micro `UD-Q4_K_XL` | 1.83 GiB | 3.19 B | 30.43 | 9.73 |
| Qwen3.5-4B `Q4_K_M` | 2.54 GiB | 4.21 B | 25.86 | 7.50 |
| Nemotron 3 Nano 4B `Q4_K_M` | 2.63 GiB | 3.97 B | 17.43 | 6.92 |
| MiniCPM5-2B `Q4_K_M` | 1.45 GiB | 2.52 B | 46.30 | 15.13 |

Qwen3.5 GGUF MMLU rerun with `enable_thinking=False` (fixed script, `n_probs=100`):
**12/30 (0.400), missing 0** — matches Modal Qwen3.5 bf16 and QuantTrio AWQ subset (12/30).

**Our shrunk builds on the identical seed-0 subset (Modal L40S, §12.3; full n=1000/300 in
parentheses):**

| build | sub MMLU (30) | sub GSM8K (5) | IF (20) | full MMLU / GSM8K |
|---|---:|---:|---:|---:|
| Qwen3.5-4B bf16 vLLM (auto KV) | 12/30 (0.400) | 5/5 (1.00) | 1.00 | 0.448 / 0.950 |
| Qwen3.5-4B NF4 HF | 13/30 (0.433) | 5/5 (1.00) | 1.00 | 0.438 / 0.953 |
| Qwen3.5-4B QuantTrio AWQ + fp8 KV | 12/30 (0.400) | 5/5 (1.00) | 1.00 | 0.454 / 0.960 |
| Qwen3.5-4B Hob-forge FP8 + fp8 KV | 10/30 (0.333) | 5/5 (1.00) | 1.00 | 0.447 / 0.953 |
| Granite 4.0-h-micro bf16 HF | 4/30 (0.133) | 3/5 (0.60) | 0.95 | 0.310 / 0.880 |
| Granite 4.0-h-micro FP8 + auto KV | 4/30 (0.133) | 4/5 (0.80) | 1.00 | 0.296 / 0.877 |
| Granite 4.0-h-micro FP8 + fp8 KV | 4/30 (0.133) | 3/5 (0.60) | 0.90 | 0.309 / 0.867 |
| Granite 4.0-h-micro NF4 HF | 6/30 (0.200) | 4/5 (0.80) | 0.80 | 0.294 / 0.840 |
| Granite 4.0-micro dense FP8 + fp8 KV | 7/30 (0.233) | 5/5 (1.00) | 0.90 | 0.314 / 0.870 |

Findings:
- **Qwen3.5-4B `Q4_K_M` GGUF matches our Qwen3.5 shrinks on all four gates** (MMLU 12/30
  = bf16/AWQ, GSM8K 5/5, IF 20/20, recall 2/2). CPU decode 7.4 tok/s is below Granite
  hybrid 10.5 and above Nemotron 6.8; MiniCPM5-2B is ~1.8x faster (13.3) at 1.5 GB but
  lower MMLU (6/30) and GSM8K (4/5).
- **Granite `UD-Q4_K_XL` GGUF matches our bf16/FP8 recipe on MMLU (4/30) and GSM8K
  (3/5 = FP8+fp8 KV, bf16)** but loses 2 IF cases vs HF bf16 (17/20 vs 19/20) and 2-3 vs
  vLLM FP8 (18-20/20); recall with the retrieval prompt is 2/2 (consistent with the
  forced-choice 0.875). Community Q4 is close, not strictly better than our FP8 recipe.
- **Same-weight external bars**: at ~2.6-2.7 GB, Qwen3.5-4B `Q4_K_M` beats Nemotron 3
  Nano 4B `Q4_K_M` on MMLU (12/30 vs 8/30), GSM8K (5/5 vs 4/5), and IF (20/20 vs 19/20).
  MiniCPM5-2B (1.5 GB) is the speed/size efficiency leader
  (48.6/13.3 tok/s, 2.66 GB anchor RSS) with 6/30 MMLU, 4/5 GSM8K, 19/20 IF — strong for 1.5 GB
  but below Qwen3.5-4B on generation/IF and far below on knowledge.
- **llama.cpp serving caveat**: default `parallel=4` multiplies context memory; use
  `--parallel 1` for single-user local serving (clean anchor and 1k-prompt peaks
  2.66-4.34 GB across all four models). Qwen3.5 MMLU requires `enable_thinking=False` in
  `/apply-template` as well as chat completions; `n_probs=100` avoids missing letter
  scores.

**HF/transformers CPU probes on local-cpu-host (transformers 5.27.1, torch 2.16.0+cpu,
bitsandbytes 0.51.0, 4 threads; `experiments/local_model_probe.py`):**

| model | load mode | load s | peak RSS | prefill tok/s | decode tok/s | anchor tokens |
|---|---|---:|---:|---:|---:|---:|
| Granite 4.0-h-micro | bf16 | 6.5 | 6.73 GB | 5.2 | 0.52 | 512 / 8 |
| Granite 4.0-h-micro | NF4 | 41.8 | 8.39 GB | 3.2 | 0.28 | 32 / 1 |
| Qwen3.5-4B | bf16 | 4.4 | 8.64 GB | 5.1 | 0.59 | 128 / 2 |
| Qwen3.5-4B | NF4 | 55.0 | 10.70 GB | 2.9 | 0.22 | 32 / 1 |

- **bitsandbytes NF4 on CPU is not a 9 GB RAM path**: peak RSS was 8.4 GB (Granite) and
  10.7 GB (Qwen3.5) — *higher* than bf16 for Qwen3.5 — and decode 0.22-0.28 tok/s.
  On GPU the same NF4 recipe measured 3.324 GB resident (L40S, §12); the CPU bnb path
  allocates far more. For CPU/9 GB local use GGUF on llama.cpp (2.66-4.30 GB anchor
  peaks, 7.4-13.3 tok/s decode), not HF NF4 on CPU.
- HF/transformers CPU decode (0.5-0.6 tok/s bf16) is ~15-25x slower than llama.cpp
  GGUF (7.4-13.3 tok/s) on the same machine.
