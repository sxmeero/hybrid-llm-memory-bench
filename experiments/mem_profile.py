"""Memory / speed / accuracy profiling for hybrid and quantized backbones.

Measures per model (Qwen3-4B-Instruct-2507 baseline vs Qwen3.5 hybrid candidates):
- analytic cache layout from config (KV bytes/token, fixed recurrent + conv state);
- resident weight storage and measured GPU bytes after load;
- runtime cache layout via ``plastic_core.harness.memory.summarize_cache`` at
  1k / 4k / 8k / 16k tokens, plus linear fit of attention-KV growth;
- peak VRAM / activation workspace and prefill + decode tokens/s on an L40S;
- deterministic capability anchors (fixed-text NLL, greedy next-token string, finite logits);
- analytic projections for 4-bit KV + 8/6-bit recurrent state (lower bounds).

``transformers>=5.25,<6`` is required for the ``qwen3_5`` hybrid architecture
(``transformers<5`` is only kept for the legacy delta-Mem runners).  Pinned here to
5.27.1 for reproducibility.

Run (weights stay in the Modal ``hf-cache`` volume, never committed):

    modal run experiments/mem_profile.py --model-id Qwen/Qwen3-4B-Instruct-2507
    modal run experiments/mem_profile.py --model-id Qwen/Qwen3.5-4B
    modal run experiments/mem_profile.py --model-id Qwen/Qwen3.5-4B --quantize-weights nf4
    modal run experiments/mem_profile.py --model-id Qwen/Qwen3.5-4B --quantize-weights nf4 --backend fla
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

def _make_image(extra_packages: tuple[str, ...] = ()) -> modal.Image:
    img = (
        modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
        .entrypoint([])
        .uv_pip_install(
            "torch",
            "transformers==5.27.1",
            "huggingface-hub",
            "hf-transfer",
            "accelerate",
            "bitsandbytes",
            *extra_packages,
        )
        # Hub kernels cache from older transformers runs is not version-matched; use the
        # in-library SDPA/pure-torch paths (or explicit fla) so the profile is deterministic.
        .env(
            {
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "USE_HUB_KERNELS": "NO",
            }
        )
    )
    # add_local_* must stay last in the image build chain.
    return img.add_local_dir(str(REPO_ROOT / "src" / "plastic_core"), "/root/plastic_core").add_local_dir(
        str(REPO_ROOT / "configs"), "/root/configs"
    )


image = _make_image()
# Same measurement with the FLA (flash-linear-attention) production kernels installed;
# transformers 5.27 picks up `fla.ops.gated_delta_rule` for the Qwen3.5 GDN layers.
image_fla = _make_image(("flash-linear-attention[cuda]",))

hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("plastic-core-mem-profile")

# Deterministic natural-text anchor (no dataset download). Long enough for 512 tokens.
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
) * 8

GOLDEN_PROMPT = "The capital of France is"


def _gpu_mem() -> dict[str, Any]:
    import torch

    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(0)),
        "reserved_bytes": int(torch.cuda.memory_reserved(0)),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "max_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
    }


def _free_cuda() -> None:
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


def _load_model(model_id: str, quantize_weights: str) -> tuple[Any, Any]:
    from plastic_core.backbone.hf_loader import load_text_lm

    tokenizer, model = load_text_lm(model_id, quantize_weights)
    print(
        "MODEL_KERNELS",
        "use_kernels=",
        getattr(model, "use_kernels", None),
        "kernels_mode=",
        getattr(model, "kernels_mode", None),
    )
    return tokenizer, model


def _forward(model: Any, *, logits_to_keep: int | None = None, **kwargs: Any) -> Any:
    """Call the model, passing ``logits_to_keep`` only when its forward accepts it.

    Prefill with ``logits_to_keep=1`` avoids materializing a [seq, vocab] logits tensor
    (e.g. ~8 GB at 16k tokens for a 248k vocab), which would otherwise dominate peak VRAM
    and is not what the production serving path does.
    """
    import inspect

    if logits_to_keep is not None:
        try:
            params = inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            params = {}
        if "logits_to_keep" in params:
            kwargs["logits_to_keep"] = logits_to_keep
    return model(**kwargs)


def _token_ids_for_length(tokenizer: Any, length: int) -> Any:
    import torch

    ids = tokenizer.encode(ANCHOR_TEXT, add_special_tokens=False)
    if len(ids) < 64:
        raise RuntimeError(f"anchor text tokenized to only {len(ids)} tokens")
    if len(ids) >= length:
        return torch.tensor([ids[:length]], dtype=torch.long, device="cuda")
    reps = (length + len(ids) - 1) // len(ids)
    tiled = (ids * reps)[:length]
    return torch.tensor([tiled], dtype=torch.long, device="cuda")


def _long_context_probe(tokenizer: Any, model: Any, context_lengths: tuple[int, ...], n_decode: int) -> list[dict[str, Any]]:
    import torch

    from plastic_core.harness.memory import summarize_cache

    out_rows: list[dict[str, Any]] = []
    for length in context_lengths:
        _free_cuda()
        input_ids = _token_ids_for_length(tokenizer, length)
        torch.cuda.reset_peak_memory_stats(0)
        pre_alloc = int(torch.cuda.memory_allocated(0))
        with torch.inference_mode():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = _forward(model, input_ids=input_ids, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            if not torch.isfinite(out.logits[:, -1, :]).all():
                raise RuntimeError(f"non-finite prefill logits at length {length}")
            cache = getattr(out, "cache", None)
            if cache is None:
                cache = getattr(out, "past_key_values", None)
            if cache is None:
                raise RuntimeError("model forward did not return a cache")
            cache_summary = summarize_cache(cache).as_dict()
            prefill_peak = _gpu_mem()
            del out
            del input_ids
            _free_cuda()

            # Fresh prefill for decode timing (cache from timing run is released above).
            input_ids = _token_ids_for_length(tokenizer, length)
            torch.cuda.reset_peak_memory_stats(0)
            out = _forward(model, input_ids=input_ids, use_cache=True, logits_to_keep=1)
            cache = getattr(out, "cache", None)
            if cache is None:
                cache = getattr(out, "past_key_values", None)
            if cache is None:
                raise RuntimeError("model forward did not return a cache")
            next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            del out
            del input_ids
            torch.cuda.synchronize()
            decode_start = time.perf_counter()
            for _ in range(n_decode):
                out = _forward(model, input_ids=next_token, cache=cache, use_cache=True, logits_to_keep=1)
                if not torch.isfinite(out.logits[:, -1, :]).all():
                    raise RuntimeError(f"non-finite decode logits at length {length}")
                next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                del out
            torch.cuda.synchronize()
            decode_end = time.perf_counter()
            decode_peak = _gpu_mem()
            del cache
            del next_token
        prefill_peak_allocated = prefill_peak["max_allocated_bytes"]
        out_rows.append(
            {
                "context_length": length,
                "prefill_seconds": t1 - t0,
                "prefill_tokens_per_sec": length / (t1 - t0),
                "n_decode": n_decode,
                "decode_seconds": decode_end - decode_start,
                "decode_tokens_per_sec": n_decode / (decode_end - decode_start),
                "pre_forward_allocated_bytes": pre_alloc,
                "resident_at_prefill_allocated_bytes": pre_alloc,
                "prefill_peak_allocated_bytes": prefill_peak_allocated,
                "prefill_peak_reserved_bytes": prefill_peak["max_reserved_bytes"],
                "decode_peak_allocated_bytes": decode_peak["max_allocated_bytes"],
                "decode_peak_reserved_bytes": decode_peak["max_reserved_bytes"],
                "cache": cache_summary,
            }
        )
        print(f"CONTEXT {length}: cache={cache_summary['total_bytes']} prefill={out_rows[-1]['prefill_tokens_per_sec']:.1f} tok/s")
    return out_rows


def _capability_anchors(tokenizer: Any, model: Any) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    ids = tokenizer.encode(ANCHOR_TEXT, add_special_tokens=False)[:512]
    input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
    with torch.inference_mode():
        logits = model(input_ids=input_ids, use_cache=False).logits
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite anchor logits")
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        target = input_ids[:, 1:]
        nll = -log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        mean_nll = float(nll.mean().item())
        if not torch.isfinite(torch.tensor(mean_nll)):
            raise RuntimeError("non-finite anchor NLL")

        prompt_ids = tokenizer.encode(GOLDEN_PROMPT, add_special_tokens=False)
        current = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        generated = []
        for _ in range(4):
            step = _forward(model, input_ids=current, use_cache=False, logits_to_keep=1)
            next_tok = step.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            if not torch.isfinite(step.logits[:, -1, :]).all():
                raise RuntimeError("non-finite golden prompt logits")
            generated.append(int(next_tok.item()))
            current = torch.cat([current, next_tok], dim=-1)
            del step
        text = tokenizer.decode(generated)
    del input_ids, logits, log_probs, nll
    _free_cuda()
    return {
        "anchor_text_tokens": len(ids),
        "anchor_text_mean_nll": mean_nll,
        "anchor_text_perplexity": float(torch.exp(torch.tensor(mean_nll)).item()),
        "golden_prompt": GOLDEN_PROMPT,
        "golden_next_tokens": generated,
        "golden_continuation": text,
    }


def _profile_impl(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    quantize_weights: str = "none",
    context_lengths: tuple[int, ...] = (1024, 4096, 8192, 16384),
    n_decode: int = 16,
    min_free_gb: float = 15.0,
) -> dict[str, Any]:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    import importlib.util
    import os
    import shutil

    import torch
    import transformers
    from transformers.integrations.hub_kernels import _kernels_enabled
    from plastic_core.harness.memory import (
        config_memory_model,
        fit_linear_growth,
        projected_quantized_memory,
        summarize_model,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in Modal container")
    torch.manual_seed(0)

    fla_version: str | None = None
    if importlib.util.find_spec("fla") is not None:
        try:
            import fla

            fla_version = str(getattr(fla, "__version__", "unknown"))
        except Exception as exc:  # pragma: no cover - optional kernel package
            fla_version = f"import_error:{exc}"
    print("FLA_VERSION", fla_version)

    print(
        "ENV_CHECK",
        "USE_HUB_KERNELS=",
        os.environ.get("USE_HUB_KERNELS"),
        "kernels_enabled=",
        _kernels_enabled(),
        "transformers=",
        transformers.__version__,
    )
    cache_root = Path("/root/.cache/huggingface")
    disk_before = shutil.disk_usage(cache_root)
    repo_dir_name = "models--" + model_id.replace("/", "--")
    cached = (cache_root / "hub" / repo_dir_name).exists()
    print(
        f"DISK before: total={disk_before.total / 1e9:.1f}GB free={disk_before.free / 1e9:.1f}GB "
        f"cached={cached} model={model_id} quant={quantize_weights}"
    )
    if not cached and disk_before.free < min_free_gb * 1e9:
        raise RuntimeError(
            f"only {disk_before.free / 1e9:.1f} GB free in hf-cache; need >= {min_free_gb} GB to download {model_id}"
        )

    run_id = uuid.uuid4().hex[:12]
    started = time.time()
    tokenizer, model = _load_model(model_id, quantize_weights)
    hf_cache_vol.commit()
    _free_cuda()

    resident = _gpu_mem()
    model_summary = summarize_model(model)
    cfg_layout = config_memory_model(model.config)
    projections = {
        f"kv{kv}_state{st}": projected_quantized_memory(model.config, kv_bits=kv, state_bits=st)
        for kv, st in ((8, 16), (4, 16), (4, 8), (4, 6))
    }

    # Warmup: compile/init lazy kernels for BOTH prefill and decode shapes once, then drop
    # caches so timing starts clean (FLA/Triton compiles the recurrent decode kernel lazily,
    # which otherwise pollutes the first decode measurement).
    warm_ids = _token_ids_for_length(tokenizer, 64)
    with torch.inference_mode():
        warm_out = _forward(model, input_ids=warm_ids, use_cache=True, logits_to_keep=1)
        warm_cache = warm_out.cache
        warm_tok = warm_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        del warm_out
        for _ in range(2):
            step_out = _forward(
                model, input_ids=warm_tok, cache=warm_cache, use_cache=True, logits_to_keep=1
            )
            warm_tok = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            del step_out
        del warm_cache
    del warm_ids, warm_tok
    _free_cuda()

    anchors = _capability_anchors(tokenizer, model)
    rows = _long_context_probe(tokenizer, model, tuple(context_lengths), n_decode)

    kv_points = {row["context_length"]: row["cache"]["attention_kv_bytes"] for row in rows}
    fixed_points = {row["context_length"]: row["cache"]["recurrent_state_bytes"] + row["cache"]["conv_state_bytes"] for row in rows}
    kv_fit = fit_linear_growth(kv_points) if len(kv_points) >= 2 else None
    for row in rows:
        row["workspace_bytes_prefill"] = (
            row["prefill_peak_allocated_bytes"] - resident["allocated_bytes"] - row["cache"]["total_bytes"]
        )
        row["workspace_bytes_decode"] = (
            row["decode_peak_allocated_bytes"] - resident["allocated_bytes"] - row["cache"]["total_bytes"]
        )

    disk_after = shutil.disk_usage(cache_root)
    return {
        "run_id": run_id,
        "model_id": model_id,
        "quantize_weights": quantize_weights,
        "transformers_version": transformers.__version__,
        "use_hub_kernels_env": os.environ.get("USE_HUB_KERNELS"),
        "hub_kernels_enabled": bool(_kernels_enabled()),
        "fla_version": fla_version,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_vram_bytes": int(torch.cuda.get_device_properties(0).total_memory),
        "disk": {
            "free_gb_before": disk_before.free / 1e9,
            "free_gb_after": disk_after.free / 1e9,
            "model_cached_before": cached,
        },
        "model_class": type(model).__name__,
        "resident_after_load": resident,
        "resident_weight_bytes": resident["allocated_bytes"],
        "model_summary": model_summary,
        "config_layout": cfg_layout,
        "anchor_capability": anchors,
        "contexts": rows,
        "kv_cache_fit": kv_fit,
        "fixed_state_points_bytes": fixed_points,
        "quantized_projections": projections,
        "wall_seconds": time.time() - started,
    }


@app.function(
    image=image,
    gpu="L40S",
    timeout=30 * 60,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def mem_profile(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    quantize_weights: str = "none",
    context_lengths: tuple[int, ...] = (1024, 4096, 8192, 16384),
    n_decode: int = 16,
    min_free_gb: float = 15.0,
) -> dict[str, Any]:
    return _profile_impl(model_id, quantize_weights, context_lengths, n_decode, min_free_gb)


@app.function(
    image=image_fla,
    gpu="L40S",
    timeout=45 * 60,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def mem_profile_fla(
    model_id: str = "Qwen/Qwen3.5-4B",
    quantize_weights: str = "none",
    context_lengths: tuple[int, ...] = (1024, 4096, 8192, 16384),
    n_decode: int = 16,
    min_free_gb: float = 15.0,
) -> dict[str, Any]:
    return _profile_impl(model_id, quantize_weights, context_lengths, n_decode, min_free_gb)


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    quantize_weights: str = "none",
    backend: str = "hf",
    context_lengths: str = "1024,4096,8192,16384",
    n_decode: int = 16,
) -> None:
    if backend not in {"hf", "fla"}:
        raise ValueError(f"backend must be 'hf' or 'fla', got {backend!r}")
    lengths = tuple(int(x) for x in context_lengths.split(",") if x.strip())
    fn = mem_profile if backend == "hf" else mem_profile_fla
    payload = fn.remote(model_id, quantize_weights, lengths, n_decode)
    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{payload['run_id']}_mem_profile_{backend}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary = [
        {
            "model_id": payload["model_id"],
            "quant": payload["quantize_weights"],
            "resident_gb": round(payload["resident_weight_bytes"] / 1e9, 3),
            "kv_bytes_per_token_measured": round(payload["kv_cache_fit"]["slope_bytes_per_token"], 1)
            if payload["kv_cache_fit"]
            else None,
            "kv_bytes_per_token_analytic": payload["config_layout"]["kv_bytes_per_token"],
            "fixed_state_mb": round(
                payload["config_layout"]["fixed_state_bytes"] / 1e6, 1
            ),
            "anchor_nll": round(payload["anchor_capability"]["anchor_text_mean_nll"], 4),
            "golden": payload["anchor_capability"]["golden_continuation"],
        }
    ]
    print("MEM_PROFILE_OK", json.dumps(summary, indent=2))
    print("WROTE", out_path)


if __name__ == "__main__":
    app.run()
