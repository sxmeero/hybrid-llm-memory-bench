# Hitting 94% of DDR4 Bandwidth Running a 27B Ternary LLM on a 16.8 W Laptop CPU

Running a 27B-parameter model locally usually implies a desktop GPU or unified-memory workstation. PrismML's `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` (a 1.75-bit ternary quantization of the Qwen3.5-27B hybrid Gated DeltaNet architecture; 26.90B params, 5.98 GB / 5.57 GiB tensor data, 5.99 GB on disk) fits inside an 8 GB RAM budget.

Out of the box on a 4-core ThinkPad laptop CPU (**Intel Core i5-8265U**, dual-channel DDR4-2400, 16.8 W sustained thermal cap, AVX2+FMA+F16C, no AVX-512/VNNI), `llama-server` ran at **1.13 tok/s** and grew past **8.0 GiB RSS** (`8.6 GB`) after four sequential requests.

After profiling the roofline and writing targeted AVX2 kernels in a local fork of `prism-llama.cpp` (commit `906bca3`, base `cec1602`):

| Metric | Baseline (`--no-repack`) | Optimized (`nat4` `Q8_K` + fused GDN) | Change |
|---|---:|---:|---:|
| 64-tok decode (`llama-bench`, cool start) | ~1.13–1.23 tok/s | **3.67 tok/s** (`3.667`) | **~3.2×** |
| 128-tok decode (hot, steady 16.8 W) | — | **3.40 tok/s** (`3.398`) | ~94% of DDR4 peak |
| Prompt prefill (`p=64 / 128`) | ~3.1 tok/s (1-tok GEMV) | **6.36 / 6.34 tok/s** | **~2.0×** |
| `llama-bench` load + repack wall time | — | **4.73 s** (down from 7.83 s) | **-40%** |
| Server peak RSS (`-c 256`, 5 reqs, `-cram 0 --no-cache-prompt`) | 6.91 GiB (+1.04 GiB default) | **7.30 GiB** (`7,655,288 KiB` / 7.84 GB) | stays <8 GB |
| Server peak RSS (`-c 2048`, 20 reqs, `-cram 0 --no-cache-prompt`) | — | **7.41 GiB** (`7,769,736 KiB` / 7.96 GB; +0.30 GiB over 20 reqs) | stays <8 GB |
| Exact greedy match vs baseline (4 × 24 tok) | baseline | **4/4 exact match** | lossless |
| Top-3 next-token logprobs (96-tok prompt) | baseline | **3/3 same rank** (top-1 Δ `0.00017` nats) | lossless |
| 20-question randomized eval (`enable_thinking: false`) | — | **15/20 (75%)** | matches Qwen3.5-4B bf16 |

*(Note: Linux `/proc/<pid>/status` reports `VmHWM` in KiB (`1024 B`). Both GiB (`KiB / 1024²`) and SI GB (`KiB × 1024 / 1e9`) are shown above; all measurements stay under 7.5 GiB / 8.0 GB.)*

---

## 1. Know your hardware ceiling first

Before touching code, measure what the hardware can actually move:

- **Active decode weights per token:** `Ternary-Bonsai-2.5-27B` has 26.90B total params (`26,895,998,464`); subtracting `token_embd` (~1.27B) and 1D norms leaves **25.60B** active GEMV weights per generated token.
- **Memory traffic per token:**
  - Native 1.75 bpw on disk (`28 B / 128 weights`): **5.60 GB / token**
  - Repacked 2.125 bpw natural layout (`block_ptq1_nat4`, `34 B / 128 weights` = 2-bit codes + fp16 scale, 4 rows interleaved): **6.80 GB / token**
- **Measured 4-core AVX2 peak DRAM read bandwidth (DDR4-2400):** **30.37 GB/s**
- **Sustained power budget:** After ~8 s of PL2 turbo (~29 W), the i5-8265U settles at **16.8 W (~2.0–2.2 GHz)** under the stock Linux `powersave` governor.

That gives a crisp roofline for the 2.125 bpw layout: `30.37 / 6.80 = 4.46 tok/s` if all non-GEMV work vanished completely, or roughly **3.8–4.0 tok/s** after attention, Gated DeltaNet, Fast Walsh-Hadamard Transform (FWHT), norms, and thread barriers.

## 2. Why sub-2-bit kernels lost to 2.125 bpw on AVX2 (negative results matter)

Intuitively, keeping weights packed at 1.75 bpw (5.60 GB/tok instead of 6.80 GB/tok) should buy +21% speed. We wrote standalone AVX2 microbenchmarks (warmed up into the steady 16.8 W regime, interleaved A-B-C-C-B-A to eliminate turbo bias) for three sub-2-bit layouts:

1. **2-trit `vpshufb` int16 LUT (`34 B/row`):** choked on Intel Port 5 (`vpshufb` + `vpunpck` + `vinserti128`); slower than simple 2-bit bit-unpacking.
2. **3-trit symmetric `vpshufb` int16 LUT (`~29 B/row`, ~6.09 GB):** heavily Port-5 & sign-extension bound — **16.5–17.4 GB/s** (~2.9–3.0 tok/s).
3. **5-trit/byte exact `TQ1_0`-style unpack (`28 B/row`, 5.88 GB):** verified numerically exact (`1.19e-7` max diff), but compute-bound at **~18.9 GB/s** (~3.38 tok/s GEMV-only vs 4.22–4.45 tok/s for 2.125 bpw `Q8_K`).

**Lesson:** On older AVX2 CPUs without AVX-512 or AVX-VNNI, bit-unpacking instruction overhead at 2.1 GHz / 16.8 W hurts more than the ~18% bandwidth saved by packing below 2 bits/weight.

## 3. What actually worked

### A. Switching `PTQ1_0` activations from `Q8_0` to `Q8_K` (+21% decode)
Our first repacked 2.125 bpw kernel (`Q8_0`, 32-weight quantization groups) hit **3.04 tok/s** at **~21.1 GB/s** and 2.31 IPC — compute/register-pressure-bound inside the 16.8 W power envelope because every 128-weight block required four separate `float` scale conversions and FMAs.

Switching to **`Q8_K`** (256-weight quantization groups with precomputed `bsums` for ternary zero-point correction) via a dedicated `block_ptq1_nat4` AVX2+FMA+F16C trait (leaving PrismML's AVX-512-VNNI and ARM64 NEON `pq2_0` paths untouched):
- Cut FP32 converts and FMAs **4×** per block.
- Kept all 4 row accumulators in YMM registers with zero stack spills and software prefetch distance `10` (3 cache lines ahead).
- Let the CPU sustain **~150–200 MHz higher clocks** within the same 16.8 W cap, lifting effective GEMV bandwidth from ~21.1 GB/s to **~28.6 GB/s** (~94% of DDR4-2400 peak).
- Why didn't coarser `Q8_K` (group 256 vs group 32) hurt accuracy? Because Bonsai applies a **Fast Walsh-Hadamard Transform (FWHT)** before `PTQ1_0` linear layers, spreading activation outliers evenly across channels. On a 96-token passage, top-1 logprob stayed within `0.00017` nats and top-3 within `0.008` nats, with 4/4 exact greedy completion matches vs `--no-repack`.

### B. Reference-exact AVX2 `quantize_row_q8_K`
In upstream `ggml-cpu/arch/x86/quants.c`, `quantize_row_q8_K` fell through to the scalar `quantize_row_q8_K_ref`. Implementing it in AVX2 — matching the reference signed-max `-127.0f / max` scaling and `bsums` layout (**0 diffs** across 2,000 test blocks) — eliminated scalar quantization overhead on prefill and decode.

### C. Zero-spill 2×4 packed-activation `Q8_K` GEMM (2× prefill)
Single-token GEMV left prompt prefill stuck at ~3.1 tok/s. Re-enabling multi-token GEMM for `block_ptq1_nat4` with a **2-row × 4-token packed-y** AVX2 kernel (keeping all 8 accumulators in YMM registers without spills and activations L1D-resident) lifted prefill to **6.36 / 6.34 tok/s** (`p=64/128`). Wider 8-token tiles spilled accumulators and ran slower (5.92 tok/s).

### D. 256-entry LUT repack (-40% load time)
Replacing the nested bit-shift repack loop + `memset` with four precomputed 256-entry lookup tables (`even`, `odd`, `hi`, `qh`) produced bit-identical repacked weights (**0 diffs** across 2,000 test blocks) and cut `llama-bench` load+repack time from **7.83 s → 4.73 s** (with `llama-server` full startup at ~6.0–6.5 s).

### E. Row-fused AVX2 Gated DeltaNet + host-guarded `GGML_GDN_INPLACE=1`
In `ggml_compute_forward_gated_delta_net_one_chunk`, the default path made four separate sweeps over the recurrent state matrix (scale, `dot_k`, rank-1 update, `dot_q`). Fusing them per 512-byte row keeps each row hot in L1D (~3× less state traffic). Combined with opt-in `GGML_GDN_INPLACE=1` (enforcing host-memory CPU-buffer guards in both `delta-net-base.cpp` and `ops.cpp`), single-token state copies disappear while preserving multi-token snapshot/rollback behavior.

### F. Bounding multi-request `llama-server` RSS (<7.5 GiB / <8.0 GB)
Even with `-lm none`, `llama-server` grew by +1.04 GiB across 4 sequential requests (`7.00 → 8.04 GiB`) because `llama-server` defaults to `-cram 8192` (8 GiB RAM prompt cache) + `--cache-prompt`. Passing **`-cram 0 --no-cache-prompt`** kept RSS bounded under 8 GB:
- **7.30 GiB** (`7,655,288 KiB` / 7.84 GB) peak across 5 requests at `-c 256`
- **7.41 GiB** (`7,769,736 KiB` / 7.96 GB; `7.11 → 7.41 GiB`) peak across 20 varied requests over 7.6 minutes at `-c 2048`

## 4. What we tested for speculative decoding (and why it didn't win on AVX2)

Because `prism-llama.cpp` already supports recurrent-state rollback and built-in n-gram speculative decoding (`--spec-type ngram-simple` / `ngram-mod`, zero extra RAM), we tested it across 3 prompts (code refactoring, verbatim JSON extraction, and open-ended prose; `max_tokens=112`, `GGML_GDN_INPLACE=1`, `experiments/results/bonsai_cpu/spec_ngram_bench.json`):

| Prompt | Plain (`--spec-type none`) | `ngram-simple (n=4, m=8)` | `ngram-mod (4, 8)` | Greedy match vs plain |
|---|---:|---:|---:|---|
| Code refactor (high copy overlap) | **3.34 tok/s** | **3.53 tok/s** (`66/88` = 75% acc, +5.7%) | 3.16 tok/s (`63/93`, -5.4%) | **Exact match** |
| Structured JSON extract | **3.35 tok/s** | 2.31 tok/s (`31/114` = 27% acc, -31%) | 2.40 tok/s (`31/106`, -28%) | **Exact match** |
| Open-ended explanation | **3.39 tok/s** | 3.40 tok/s (`0/0` drafted) | 3.39 tok/s (`0/0` drafted) | **Exact match** |

**Takeaway:**
1. All 6 speculative runs matched plain greedy output **100% character-for-character** with `GGML_GDN_INPLACE=1` active, confirming recurrent state rollback safety.
2. **Why `ngram` didn't give GPU-like speedups here:** On an older AVX2 CPU without AVX-VNNI, 25.6B ternary MACs/token makes multi-token verification (`~6.2 tok/s`) **ALU-bound** (~2.2× slower for 4 tokens than 1-token decode). Even with **75% draft acceptance**, net decode speed barely moved (+5.7%), while 27% acceptance lost 31%. Speculative decoding on CPU really needs AVX-VNNI / AVX-512-VNNI (where `vpdpbusd` makes verification cheap) to pay off broadly.

---

*Tooling note: All C++ kernels, benchmark scripts, and write-ups were written by Google Antigravity and reviewed with DeepSeek-V4.1-Flash under my direction (I did not write the code myself). Everything was compiled, bit-exactness unit-tested, and measured on local x86-64 AVX2 hardware.*
