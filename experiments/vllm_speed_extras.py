"""vLLM serving speed extras: speculative decoding, FP8/AWQ checkpoints, multi-sequence throughput.

Measures accuracy-neutral speed levers on top of the locked Qwen3.5 recipe (L40S, vLLM 0.36):
- decode tok/s with the locked stack (AWQ + fp8 KV + bf16 state) vs baseline bf16;
- speculative decoding: n-gram (zero extra weights) and draft model Qwen3.5-0.8B;
- released FP8 checkpoint (Hob-forge/Qwen3.5-4B-FP8) speed/capacity;
- multi-sequence throughput (max_num_seqs=8) vs single-sequence decode at 1k/4k contexts.

Protocol matches ``experiments/vllm_bench.py``: fixed tiled anchor prompt, prefill from
max_tokens=1, decode from max_tokens=1+decode_steps minus prefill, no prefix caching.

Run:
    modal run experiments/vllm_speed_extras.py --variant locked_spec_ngram
    modal run experiments/vllm_speed_extras.py --variant locked_spec_draft
    modal run experiments/vllm_speed_extras.py --variant fp8_checkpoint
    modal run experiments/vllm_speed_extras.py --variant throughput
"""

from __future__ import annotations

import json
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
app = modal.App("plastic-core-vllm-speed-extras")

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


_NATURAL_WORDS = (
    "river mountain garden window market letter engine paper candle bridge station "
    "meadow harbor copper silver yellow purple morning evening winter summer teacher "
    "student doctor farmer pilot sailor baker painter driver reader writer speaker "
    "quiet careful sudden gentle steady early late nearby distant simple complex "
    "measure record compare explain describe observe calculate estimate verify "
    "travel arrive depart return gather scatter divide combine balance arrange "
    "the a of to in on at for with from by about into over under between through "
    "and or but while because although however therefore meanwhile afterwards "
    "one two three four five six seven eight nine ten twenty fifty hundred "
    "quickly slowly carefully clearly briefly finally recently usually rarely "
    "table chair bottle basket ladder blanket curtain carpet pillow mirror clock "
    "apple orange lemon peach berry wheat barley cotton linen wool leather glass "
    "village city island valley forest desert coast field orchard vineyard "
    "yesterday tomorrow today often seldom always never perhaps maybe certainly"
).split()


def _ids_for_length(tokenizer: Any, length: int, prompt_mode: str = "anchor", seed: int = 1234) -> list[int]:
    if prompt_mode == "anchor":
        ids = tokenizer.encode(ANCHOR_TEXT, add_special_tokens=False)
        if len(ids) < 64:
            raise RuntimeError("anchor text tokenized to too few tokens")
        if len(ids) >= length:
            return [int(x) for x in ids[:length]]
        reps = (length + len(ids) - 1) // len(ids)
        return [int(x) for x in (ids * reps)[:length]]
    if prompt_mode == "natural":
        # Deterministic pseudo-random prose: no long repeated spans, so n-gram speculative
        # decoding gets no free hits (contrast with the tiled anchor prompt).
        import random

        rng = random.Random(seed + int(length))
        ids: list[int] = []
        sentence_words: list[str] = []
        while len(ids) < length:
            w = rng.choice(_NATURAL_WORDS)
            sentence_words.append(w)
            if len(sentence_words) >= rng.randint(8, 16):
                sentence_words[0] = sentence_words[0].capitalize()
                text = " ".join(sentence_words) + rng.choice([". ", "? ", "; ", ", "])
                ids.extend(int(x) for x in tokenizer.encode(text, add_special_tokens=False))
                sentence_words = []
        return ids[:length]
    raise ValueError(f"unknown prompt_mode {prompt_mode!r}")


@app.function(
    image=image,
    gpu="L40S",
    timeout=45 * 60,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def vllm_speed_extras(
    variant: str = "locked_spec_ngram",
    model_id: str = "cyankiwi/Qwen3.5-4B-AWQ-4bit",
    draft_model: str = "Qwen/Qwen3.5-0.8B",
    kv_cache_dtype: str = "fp8",
    mamba_ssm_cache_dtype: str = "bfloat16",
    max_model_len: int = 20480,
    gpu_memory_utilization: float = 0.80,
    context_lengths: tuple[int, ...] = (1024, 4096, 16384),
    decode_steps: int = 32,
    num_speculative_tokens: int = 3,
    quantization: str = "",
    prompt_mode: str = "anchor",
) -> dict[str, Any]:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    import os

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_CACHE_ROOT", "/root/.cache/huggingface/vllm_cache")
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in Modal container")
    run_id = uuid.uuid4().hex[:12]
    started = time.time()

    speculative: dict[str, Any] | None = None
    if variant == "locked_spec_ngram":
        speculative = {
            "method": "ngram",
            "num_speculative_tokens": num_speculative_tokens,
            "prompt_lookup_max": 4,
        }
    elif variant == "locked_spec_draft":
        speculative = {
            "method": "draft_model",
            "model": draft_model,
            "num_speculative_tokens": num_speculative_tokens,
        }
    elif variant == "locked_spec_mtp":
        speculative = {
            "method": "mtp",
            "num_speculative_tokens": num_speculative_tokens,
        }
    elif variant in {"locked_plain", "fp8_checkpoint", "throughput"}:
        speculative = None
    else:
        raise ValueError(f"unknown variant {variant!r}")

    if variant == "fp8_checkpoint":
        model_id = "Hob-forge/Qwen3.5-4B-FP8"
        kv_cache_dtype = "auto"
        mamba_ssm_cache_dtype = "auto"

    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "dtype": "bfloat16",
        "max_model_len": int(max_model_len),
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "kv_cache_dtype": kv_cache_dtype,
        "enable_prefix_caching": False,
        "enable_extensible_kv_cache": False,
        "max_num_seqs": 8 if variant == "throughput" else 1,
        "max_num_batched_tokens": int(max_model_len),
        "trust_remote_code": False,
    }
    if mamba_ssm_cache_dtype != "auto":
        llm_kwargs["mamba_ssm_cache_dtype"] = mamba_ssm_cache_dtype
    if "qwen3.5" in model_id.lower():
        llm_kwargs["language_model_only"] = True
    if quantization:
        llm_kwargs["quantization"] = quantization
    if speculative is not None:
        llm_kwargs["speculative_config"] = speculative
    print("VLLM_INIT", vllm.__version__, json.dumps({k: str(v) for k, v in llm_kwargs.items()}))
    llm = LLM(**llm_kwargs)
    print("VLLM_READY", round(time.time() - started, 1))
    tokenizer = llm.get_tokenizer()

    # Cache config snapshot (if exposed)
    cache_info: dict[str, Any] = {}
    try:
        cache_cfg = llm.llm_engine.vllm_config.cache_config
        for attr in (
            "block_size",
            "num_gpu_blocks",
            "kv_cache_size_tokens",
            "kv_cache_max_concurrency",
            "cache_dtype",
            "mamba_ssm_cache_dtype",
        ):
            if hasattr(cache_cfg, attr):
                cache_info[attr] = getattr(cache_cfg, attr)
    except Exception as exc:  # pragma: no cover - API drift
        cache_info["error"] = f"{type(exc).__name__}: {exc}"

    contexts: list[dict[str, Any]] = []
    for length in context_lengths:
        ids = _ids_for_length(tokenizer, int(length), prompt_mode=prompt_mode)
        prompt = {"prompt_token_ids": ids}
        # warmup
        llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=2), use_tqdm=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out = llm.generate(
            [prompt], SamplingParams(temperature=0.0, max_tokens=1 + decode_steps), use_tqdm=False
        )
        torch.cuda.synchronize()
        total_s = time.perf_counter() - t0
        decode_s = max(total_s - prefill_s, 1e-6)
        generated = len(out[0].outputs[0].token_ids) if out[0].outputs else 0
        row: dict[str, Any] = {
            "context_length": int(length),
            "prefill_tokens_per_sec": length / prefill_s,
            "decode_tokens_per_sec": generated / decode_s,
            "decode_generated_tokens": generated,
            "total_seconds": total_s,
        }
        # speculative acceptance stats if exposed
        metrics = getattr(llm, "llm_engine", None)
        if metrics is not None and hasattr(metrics, "get_metrics"):
            try:
                m = metrics.get_metrics()
                spec = [x for x in m if "spec" in str(getattr(x, "name", "")).lower()]
                if spec:
                    row["spec_metrics"] = [
                        {"name": getattr(x, "name", None), "value": getattr(x, "value", None)}
                        for x in spec[:12]
                    ]
            except Exception:
                pass
        contexts.append(row)
        print(
            "CTX",
            length,
            f"prefill={row['prefill_tokens_per_sec']:.1f}",
            f"decode={row['decode_tokens_per_sec']:.1f}",
        )

    throughput_rows: list[dict[str, Any]] = []
    if variant == "throughput":
        for length in (1024, 4096):
            ids = _ids_for_length(tokenizer, int(length), prompt_mode=prompt_mode)
            prompts = [{"prompt_token_ids": ids} for _ in range(8)]
            llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=2), use_tqdm=False)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs = llm.generate(
                prompts, SamplingParams(temperature=0.0, max_tokens=decode_steps), use_tqdm=False
            )
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            out_tokens = sum(len(o.outputs[0].token_ids) for o in outs if o.outputs)
            row = {
                "context_length": int(length),
                "batch_size": 8,
                "max_tokens": decode_steps,
                "wall_seconds": wall,
                "output_tokens_per_sec": out_tokens / wall,
                "prompt_plus_output_tokens_per_sec": (8 * length + out_tokens) / wall,
            }
            throughput_rows.append(row)
            print("THROUGHPUT", length, f"{row['output_tokens_per_sec']:.1f} out tok/s")

    return {
        "run_id": run_id,
        "variant": variant,
        "model_id": model_id,
        "draft_model": draft_model if variant == "locked_spec_draft" else None,
        "speculative_config": speculative,
        "kv_cache_dtype": kv_cache_dtype,
        "mamba_ssm_cache_dtype": mamba_ssm_cache_dtype,
        "vllm_version": vllm.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "cache_config": cache_info,
        "prompt_mode": prompt_mode,
        "contexts": contexts,
        "throughput": throughput_rows,
        "wall_seconds": time.time() - started,
    }


@app.local_entrypoint()
def main(
    variant: str = "locked_spec_ngram",
    model_id: str = "cyankiwi/Qwen3.5-4B-AWQ-4bit",
    draft_model: str = "Qwen/Qwen3.5-0.8B",
    kv_cache_dtype: str = "fp8",
    mamba_ssm_cache_dtype: str = "bfloat16",
    max_model_len: int = 20480,
    context_lengths: str = "1024,4096,16384",
    decode_steps: int = 32,
    num_speculative_tokens: int = 3,
    quantization: str = "",
    prompt_mode: str = "anchor",
) -> None:
    lengths = tuple(int(x) for x in context_lengths.split(",") if x.strip())
    payload = vllm_speed_extras.remote(
        variant,
        model_id,
        draft_model,
        kv_cache_dtype,
        mamba_ssm_cache_dtype,
        max_model_len,
        0.80,
        lengths,
        decode_steps,
        num_speculative_tokens,
        quantization,
        prompt_mode,
    )
    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    qslug = f"_{payload['model_id'].split('/')[-1]}" if "qwen3.5" not in payload["model_id"].lower() else ""
    mode_slug = "" if prompt_mode == "anchor" else f"_{prompt_mode}"
    out_path = out_dir / f"{payload['run_id']}_vllm_speed_{variant}{qslug}{mode_slug}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        "VLLM_SPEED_OK",
        json.dumps(
            {
                "variant": variant,
                "model_id": payload["model_id"],
                "contexts": [
                    {
                        "L": c["context_length"],
                        "prefill": round(c["prefill_tokens_per_sec"], 1),
                        "decode": round(c["decode_tokens_per_sec"], 1),
                    }
                    for c in payload["contexts"]
                ],
                "throughput": payload["throughput"],
                "wall_seconds": round(payload["wall_seconds"], 1),
            },
            indent=2,
        ),
    )
    print("WROTE", out_path)


if __name__ == "__main__":
    app.run()
