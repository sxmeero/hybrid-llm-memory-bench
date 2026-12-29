"""vLLM serving benchmark (Step 2 of the memory-first path).

Measures production-serving speed, KV cache capacity, and optional quantized KV/state
settings on Modal L40S with vLLM 0.36.0 (supports Qwen3.5 Gated DeltaNet hybrid models):
- fixed prefill prompt lengths 1k / 4k / 8k / 16k (no prefix caching, single sequence);
- prefill tok/s from a max_tokens=1 call (prefill + first token) and decode tok/s from
  the difference against a max_tokens=1+decode_steps call (min of repeats);
- cache_config after init: kv_cache_size_tokens, kv_cache_max_concurrency, num_gpu_blocks,
  resolved cache dtypes; plus vLLM's captured memory log lines;
- optional kv_cache_dtype (e.g. fp8 / int8_per_token_head) and mamba_ssm_cache_dtype.
  Qwen3.5 Gated DeltaNet layers accept only float32/float16/bfloat16 state dtypes in vLLM
  0.36; int8/fp8 state is Mamba2-only (see `experiments/logs/vllm_mamba_int8_*.log`);
- optional mamba_backend / use_replayssm (FlashInfer ReplaySSM decode path);
- optional language_model_only for Qwen3.5 (skip vision tower, matching the text-only
  Hugging Face measurement path).

This benchmark is for speed/capacity comparisons at a fixed gpu_memory_utilization; the
minimum-footprint measurements are in experiments/mem_profile.py.

Run:
    modal run experiments/vllm_bench.py --model-id Qwen/Qwen3-4B-Instruct-2507
    modal run experiments/vllm_bench.py --model-id Qwen/Qwen3.5-4B
    modal run experiments/vllm_bench.py --model-id Qwen/Qwen3.5-4B --kv-cache-dtype fp8
    modal run experiments/vllm_bench.py --model-id Qwen/Qwen3.5-4B --mamba-ssm-cache-dtype bfloat16
    modal run experiments/vllm_bench.py --model-id cyankiwi/Qwen3.5-4B-AWQ-4bit
    modal run experiments/vllm_bench.py --model-id cyankiwi/Qwen3.5-4B-AWQ-4bit --kv-cache-dtype fp8 --mamba-ssm-cache-dtype bfloat16
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "vllm==0.36.0",
        "huggingface-hub",
        "hf-transfer",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(str(REPO_ROOT / "src" / "plastic_core"), "/root/plastic_core")
    .add_local_dir(str(REPO_ROOT / "configs"), "/root/configs")
)

hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("plastic-core-vllm-bench")

ANCHOR_TEXT = (
    "A careful engineering log records what was attempted, what was measured, and what "
    "remained uncertain. Memory accounting must separate resident model weights from the "
    "per-token cache that grows with context. A hybrid backbone interleaves full attention "
    "layers with linear recurrent layers: the former store keys and values per token, while "
    "the latter keep a fixed-size state regardless of how many tokens have been processed. "
    "Quantization reduces the number of bits used to store weights, cache entries, and "
    "recurrent state, but every reduction must be checked against task accuracy and speed. "
    "A benchmark is useful only when its protocol is stated plainly and its numbers are "
    "reproducible on the same hardware with the same software versions. "
) * 12


class _LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
        except Exception:
            return
        keywords = (
            "KV cache",
            "GiB",
            "memory",
            "weights",
            "profiling",
            "Profiling",
            "mamba",
            "Mamba",
            "quant",
            "graph",
        )
        if any(k in msg for k in keywords):
            self.messages.append(msg)


def _ids_for_length(tokenizer: Any, length: int) -> list[int]:
    ids = tokenizer.encode(ANCHOR_TEXT, add_special_tokens=False)
    if len(ids) < 64:
        raise RuntimeError(f"anchor text tokenized to only {len(ids)} tokens")
    if len(ids) >= length:
        return [int(x) for x in ids[:length]]
    reps = (length + len(ids) - 1) // len(ids)
    return [int(x) for x in (ids * reps)[:length]]


def _resolve_lm_only(model_id: str, language_model_only: str) -> bool:
    if language_model_only == "yes":
        return True
    if language_model_only == "no":
        return False
    return "qwen3.5" in model_id.lower()


@app.function(
    image=image,
    gpu="L40S",
    timeout=45 * 60,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def vllm_bench(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    kv_cache_dtype: str = "auto",
    mamba_ssm_cache_dtype: str = "auto",
    mamba_backend: str = "auto",
    use_replayssm: bool = False,
    language_model_only: str = "auto",
    gpu_memory_utilization: float = 0.80,
    max_model_len: int = 20480,
    context_lengths: tuple[int, ...] = (1024, 4096, 8192, 16384),
    decode_steps: int = 16,
    n_repeats: int = 2,
    quantization: str = "",
) -> dict[str, Any]:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in Modal container")
    run_id = uuid.uuid4().hex[:12]
    started = time.time()

    cap = _LogCapture()
    vllm_logger = logging.getLogger("vllm")
    vllm_logger.addHandler(cap)

    total_mem, free_before = torch.cuda.mem_get_info()
    used_before = total_mem - free_before
    print(
        "GPU",
        torch.cuda.get_device_name(0),
        "total_gb",
        round(total_mem / 1e9, 2),
        "used_before_gb",
        round(used_before / 1e9, 2),
    )

    import vllm
    from vllm import LLM, SamplingParams

    lm_only = _resolve_lm_only(model_id, language_model_only)
    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "dtype": "bfloat16",
        "max_model_len": int(max_model_len),
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "kv_cache_dtype": kv_cache_dtype,
        "enable_prefix_caching": False,
        "enable_extensible_kv_cache": False,
        "max_num_seqs": 1,
        "max_num_batched_tokens": int(max_model_len),
        "trust_remote_code": False,
    }
    if mamba_ssm_cache_dtype != "auto":
        llm_kwargs["mamba_ssm_cache_dtype"] = mamba_ssm_cache_dtype
    if mamba_backend != "auto":
        llm_kwargs["mamba_backend"] = mamba_backend
    if use_replayssm:
        llm_kwargs["use_replayssm"] = True
    if lm_only:
        llm_kwargs["language_model_only"] = True
    if quantization:
        llm_kwargs["quantization"] = quantization
    print("VLLM_INIT", vllm.__version__, json.dumps({k: str(v) for k, v in llm_kwargs.items()}))

    t_init0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    t_init = time.perf_counter() - t_init0
    torch.cuda.synchronize()
    total_mem2, free_after = torch.cuda.mem_get_info()
    used_after_init = total_mem2 - free_after
    print(
        "VLLM_READY",
        f"init_s={t_init:.1f}",
        f"used_after_init_gb={used_after_init / 1e9:.2f}",
        "logs_captured=",
        len(cap.messages),
    )

    cache_info: dict[str, Any] = {}
    try:
        cfg = llm.llm_engine.vllm_config.cache_config
        for attr in (
            "block_size",
            "num_gpu_blocks",
            "kv_cache_size_tokens",
            "kv_cache_max_concurrency",
            "cache_dtype",
            "mamba_cache_dtype",
            "mamba_ssm_cache_dtype",
            "gpu_memory_utilization",
            "enable_prefix_caching",
            "kv_cache_memory_bytes",
        ):
            try:
                val = getattr(cfg, attr)
                cache_info[attr] = val if isinstance(val, (int, float, str, bool, type(None))) else str(val)
            except Exception:
                cache_info[attr] = None
    except Exception as exc:
        cache_info["error"] = f"{type(exc).__name__}: {exc}"
    try:
        mcfg = llm.llm_engine.vllm_config.model_config
        for attr in ("max_model_len", "dtype", "quantization", "is_multimodal_model"):
            try:
                val = getattr(mcfg, attr)
                cache_info[f"model_{attr}"] = val if isinstance(val, (int, float, str, bool, type(None))) else str(val)
            except Exception:
                cache_info[f"model_{attr}"] = None
    except Exception as exc:
        cache_info["model_error"] = f"{type(exc).__name__}: {exc}"
    print("CACHE_INFO", json.dumps(cache_info, default=str))

    tokenizer = llm.get_tokenizer()
    sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    spk = SamplingParams(temperature=0.0, max_tokens=1 + int(decode_steps), ignore_eos=True)

    def _timed_generate(prompt_ids: list[int], sampling: Any) -> tuple[float, Any]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = llm.generate({"prompt_token_ids": prompt_ids}, sampling, use_tqdm=False)
        torch.cuda.synchronize()
        return time.perf_counter() - t0, out

    # Warmup both a short and the longest context (kernel/cudagraph warmup).
    for warm_len in (64, int(max(context_lengths))):
        warm_ids = _ids_for_length(tokenizer, min(warm_len, int(max_model_len) - 64))
        _timed_generate(warm_ids, SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True))
    print("WARMUP_DONE")

    rows: list[dict[str, Any]] = []
    sample_text = None
    for length in context_lengths:
        length = int(length)
        prompt_ids = _ids_for_length(tokenizer, length)
        prefill_times: list[float] = []
        total_times: list[float] = []
        out_prefill = None
        out_total = None
        for _ in range(int(n_repeats)):
            t1, out_prefill = _timed_generate(prompt_ids, sp1)
            prefill_times.append(t1)
            tk, out_total = _timed_generate(prompt_ids, spk)
            total_times.append(tk)
        prefill_min = min(prefill_times)
        total_min = min(total_times)
        decode_time = max(1e-6, total_min - prefill_min)
        if sample_text is None:
            try:
                toks = out_prefill[0].outputs[0].token_ids
                sample_text = tokenizer.decode(toks, skip_special_tokens=True)
            except Exception:
                sample_text = None
        n_prompt_tokens = len(prompt_ids)
        n_out = len(out_total[0].outputs[0].token_ids) if out_total else 0
        row = {
            "context_length": length,
            "n_prompt_tokens": n_prompt_tokens,
            "prefill_seconds_min": prefill_min,
            "prefill_seconds_runs": prefill_times,
            "total_seconds_min": total_min,
            "total_seconds_runs": total_times,
            "decode_steps": int(decode_steps),
            "decode_seconds_est": decode_time,
            "prefill_tokens_per_sec": n_prompt_tokens / prefill_min,
            "decode_tokens_per_sec": int(decode_steps) / decode_time,
            "prefill_output_tokens": 1,
            "total_output_tokens_observed": n_out,
        }
        rows.append(row)
        print(
            f"VLLM_CTX {length}: prefill={row['prefill_tokens_per_sec']:.0f} tok/s "
            f"decode={row['decode_tokens_per_sec']:.1f} tok/s out_total={n_out}"
        )

    torch.cuda.synchronize()
    total_mem3, free_after_runs = torch.cuda.mem_get_info()
    used_after_runs = total_mem3 - free_after_runs
    hf_cache_vol.commit()

    logs = []
    seen = set()
    for msg in cap.messages:
        if msg not in seen:
            seen.add(msg)
            logs.append(msg)
    return {
        "run_id": run_id,
        "model_id": model_id,
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "requested": {
            "kv_cache_dtype": kv_cache_dtype,
            "mamba_ssm_cache_dtype": mamba_ssm_cache_dtype,
            "mamba_backend": mamba_backend,
            "use_replayssm": bool(use_replayssm),
            "language_model_only": lm_only,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "context_lengths": [int(x) for x in context_lengths],
            "decode_steps": decode_steps,
            "n_repeats": n_repeats,
        },
        "llm_kwargs": {k: str(v) for k, v in llm_kwargs.items()},
        "memory": {
            "gpu_total_bytes": total_mem2,
            "used_before_load_bytes": used_before,
            "used_after_init_bytes": used_after_init,
            "used_after_runs_bytes": used_after_runs,
            "init_seconds": t_init,
        },
        "cache_config": cache_info,
        "contexts": rows,
        "sample_first_token_text": sample_text,
        "vllm_logs": logs[:120],
        "wall_seconds": time.time() - started,
    }


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    kv_cache_dtype: str = "auto",
    mamba_ssm_cache_dtype: str = "auto",
    mamba_backend: str = "auto",
    use_replayssm: bool = False,
    language_model_only: str = "auto",
    gpu_memory_utilization: float = 0.80,
    max_model_len: int = 20480,
    context_lengths: str = "1024,4096,8192,16384",
    decode_steps: int = 16,
    n_repeats: int = 2,
    quantization: str = "",
) -> None:
    lengths = tuple(int(x) for x in context_lengths.split(",") if x.strip())
    payload = vllm_bench.remote(
        model_id,
        kv_cache_dtype,
        mamba_ssm_cache_dtype,
        mamba_backend,
        use_replayssm,
        language_model_only,
        gpu_memory_utilization,
        max_model_len,
        lengths,
        decode_steps,
        n_repeats,
        quantization,
    )
    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_id.replace("/", "_").replace(".", "p")
    kv_slug = kv_cache_dtype.replace("/", "_").replace(".", "p")
    mamba_slug = mamba_ssm_cache_dtype.replace("/", "_").replace(".", "p")
    rs = "-replayssm" if use_replayssm else ""
    quant_slug = f"_q{quantization.replace('/', '_').replace('.', 'p')}" if quantization else ""
    out_path = (
        out_dir
        / f"{payload['run_id']}_vllm_{slug}_{kv_slug}_mamba-{mamba_slug}{rs}{quant_slug}.json"
    )
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary = {
        "model_id": model_id,
        "kv_cache_dtype": kv_cache_dtype,
        "mamba_ssm_cache_dtype": mamba_ssm_cache_dtype,
        "mamba_backend": mamba_backend,
        "use_replayssm": use_replayssm,
        "kv_cache_size_tokens": payload["cache_config"].get("kv_cache_size_tokens"),
        "kv_cache_max_concurrency": payload["cache_config"].get("kv_cache_max_concurrency"),
        "num_gpu_blocks": payload["cache_config"].get("num_gpu_blocks"),
        "used_after_init_gb": round(payload["memory"]["used_after_init_bytes"] / 1e9, 2),
        "contexts": [
            {
                "L": r["context_length"],
                "prefill_tok_s": round(r["prefill_tokens_per_sec"], 1),
                "decode_tok_s": round(r["decode_tokens_per_sec"], 1),
            }
            for r in payload["contexts"]
        ],
        "wall_seconds": round(payload["wall_seconds"], 1),
    }
    print("VLLM_BENCH_OK", json.dumps(summary, indent=2))
    print("WROTE", out_path)


if __name__ == "__main__":
    app.run()
