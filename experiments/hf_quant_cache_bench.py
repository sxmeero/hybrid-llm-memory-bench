"""HF custom quantized hybrid cache: 4-bit KV + 8-bit Gated DeltaNet state with error feedback.

transformers 5.27.1 ``QuantizedCache`` rejects Qwen3.5 because it only supports full-attention
models (``linear_attention`` layers raise). This probe composes the public cache-layer API
into a hybrid cache:
- full-attention layers: ``Int4KVLayer(QuantizedLayer)`` storing packed group-wise int4
  keys/values (group size 64 along head_dim) with fp32 scales and a 128-token bf16 residual
  window (inherited from ``QuantizedLayer``);
- linear-attention layers: ``Int8StateLayer(LinearAttentionLayer)`` storing the Gated
  DeltaNet recurrent state as per-tensor int8 + fp32 scale, plus an int8 error-feedback
  buffer (``err = (state + err) - dequant(q)``) so quantization error carries to the next
  update; conv state stays bf16. The control variant stores the recurrent state as bf16
  (the same footprint as int8 state + int8 error buffer).

Measures cache bytes at 1k/4k tokens, greedy continuation match vs the default bf16 hybrid
cache, and teacher-forced continuation NLL. Runs on Modal L40S (transformers==5.27.1).

Run: modal run experiments/hf_quant_cache_bench.py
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
        "torch",
        "transformers==5.27.1",
        "huggingface-hub",
        "hf-transfer",
        "accelerate",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "USE_HUB_KERNELS": "NO",
        }
    )
    .add_local_dir(str(REPO_ROOT / "src" / "plastic_core"), "/root/plastic_core")
)

hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("plastic-core-hf-quant-cache")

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


def _pack_int4(values: Any) -> Any:
    import torch

    shifted = (values + 8).clamp(0, 15).to(torch.uint8)
    low = shifted[..., 0::2]
    high = shifted[..., 1::2]
    return low | (high << 4)


def _unpack_int4(packed: Any) -> Any:
    import torch

    low = (packed & 0x0F).to(torch.int16) - 8
    high = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    stacked = torch.stack([low, high], dim=-1)
    return stacked.reshape(*packed.shape[:-1], packed.shape[-1] * 2).float()


def _quantize_int8(tensor: Any) -> tuple[Any, Any]:
    import torch

    x = tensor.float()
    scale = (x.abs().amax().clamp(min=torch.finfo(torch.float32).tiny) / 127.0).float()
    q = torch.round(x / scale).clamp(-127, 127).to(torch.int8)
    return q, scale


@app.function(
    image=image,
    gpu="L40S",
    timeout=30 * 60,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def run_hf_quant_cache_bench(
    model_id: str = "Qwen/Qwen3.5-4B",
    prompt_tokens: int = 1024,
    long_prompt_tokens: int = 4096,
    continuation_tokens: int = 64,
    greedy_steps: int = 8,
    kv_bits: int = 4,
    kv_group_size: int = 64,
    residual_length: int = 128,
) -> dict[str, Any]:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import (
        Cache,
        CacheLayerMixin,
        DummyLayer,
        LinearAttentionCacheLayerMixin,
        LinearAttentionLayer,
        QuantizedLayer,
        get_layer_types_and_kwargs,
    )

    if kv_bits != 4:
        raise ValueError("this probe implements 4-bit KV only")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in Modal container")
    run_id = uuid.uuid4().hex[:12]
    started = time.time()

    class Int4KVLayer(QuantizedLayer):
        """Group-wise symmetric int4 keys/values packed two per uint8."""

        def __init__(
            self,
            group_size: int = 64,
            residual_length: int = 128,
        ):
            super().__init__(
                nbits=4,
                axis_key=0,
                axis_value=0,
                q_group_size=group_size,
                residual_length=residual_length,
            )
            self.group_size = group_size

        def _quantize(self, tensor: Any, axis: int = 0) -> tuple[Any, Any]:
            orig_shape = tensor.shape
            dim = orig_shape[-1]
            if dim % self.group_size != 0:
                raise ValueError(f"last dim {dim} not divisible by group size {self.group_size}")
            grouped = tensor.float().reshape(*orig_shape[:-1], dim // self.group_size, self.group_size)
            amax = grouped.abs().amax(dim=-1, keepdim=True)
            scale = (amax / 7.0).clamp(min=torch.finfo(torch.float32).tiny)
            q = torch.round(grouped / scale).clamp(-8, 7)
            packed = _pack_int4(q)
            return packed, scale.squeeze(-1)

        def _dequantize(self, quantized: tuple[Any, Any]) -> Any:
            # packed: [..., groups, group//2]; unpack -> [..., groups, group]
            packed, scale = quantized
            values = _unpack_int4(packed) * scale.unsqueeze(-1)
            values = values.reshape(*packed.shape[:-2], -1)
            return values.to(self.keys.dtype)

    class Int8StateLayer(LinearAttentionLayer):
        """Linear-attention layer with int8 recurrent state + int8 error feedback."""

        def __init__(
            self,
            state_bits: int = 8,
            use_error_feedback: bool = True,
            number_of_states: int = 1,
            **kwargs: Any,
        ):
            super().__init__(number_of_states=number_of_states, **kwargs)
            if state_bits not in (8, 16):
                raise ValueError("state_bits must be 8 or 16")
            self.state_bits = state_bits
            self.use_error_feedback = bool(use_error_feedback)
            self._q_state: dict[int, Any] = {}
            self._q_scale: dict[int, Any] = {}
            self._err_state: dict[int, Any] = {}
            self._err_scale: dict[int, Any] = {}
            self._fp32_state: dict[int, Any] = {}

        def reset(self) -> None:
            super().reset()
            self._q_state.clear()
            self._q_scale.clear()
            self._err_state.clear()
            self._err_scale.clear()
            self._fp32_state.clear()

        def update_recurrent_state(self, recurrent_states: Any, state_idx: int = 0, **kwargs: Any) -> Any:
            if isinstance(recurrent_states, list):
                raise ValueError("list recurrent states not supported by probe")
            if self.state_bits == 16:
                if self.dtype is None:
                    self.device = recurrent_states.device
                    self.dtype = recurrent_states.dtype
                stored = recurrent_states.to(self.dtype)
                if state_idx not in self._fp32_state:
                    self._fp32_state[state_idx] = torch.zeros_like(stored)
                    self.recurrent_states[state_idx] = self._fp32_state[state_idx]
                    self.is_recurrent_states_initialized[state_idx] = True
                self._fp32_state[state_idx].copy_(stored)
                return self._fp32_state[state_idx]
            if self.device is None:
                self.device = recurrent_states.device
                self.dtype = recurrent_states.dtype
            x = recurrent_states.float()
            if self.use_error_feedback and state_idx in self._err_state:
                err = self._err_state[state_idx].float() * self._err_scale[state_idx]
                x = x + err
            q, scale = _quantize_int8(x)
            dq = q.float() * scale
            self._q_state[state_idx] = q
            self._q_scale[state_idx] = scale
            if self.use_error_feedback:
                err = x - dq
                eq, escale = _quantize_int8(err)
                self._err_state[state_idx] = eq
                self._err_scale[state_idx] = escale
            return dq.to(self.dtype)

        def get_recurrent(self, state_idx: int = 0) -> Any:
            if self.state_bits == 16:
                return self._fp32_state.get(state_idx)
            if state_idx not in self._q_state:
                return None
            return (self._q_state[state_idx].float() * self._q_scale[state_idx]).to(self.dtype)

        def state_bytes(self) -> dict[str, int]:
            q_bytes = sum(t.numel() * t.element_size() for t in self._q_state.values())
            q_scale = sum(t.numel() * t.element_size() for t in self._q_scale.values())
            e_bytes = sum(t.numel() * t.element_size() for t in self._err_state.values())
            e_scale = sum(t.numel() * t.element_size() for t in self._err_scale.values())
            fp32 = sum(t.numel() * t.element_size() for t in self._fp32_state.values())
            return {
                "state_int8_bytes": q_bytes,
                "state_scale_bytes": q_scale,
                "error_int8_bytes": e_bytes,
                "error_scale_bytes": e_scale,
                "state_fp32_bytes": fp32,
            }

    class HybridQuantCache(Cache):
        def __init__(
            self,
            config: Any,
            state_bits: int = 8,
            use_error_feedback: bool = True,
            group_size: int = 64,
            residual_length: int = 128,
        ):
            text_config = config.get_text_config(decoder=True)
            layer_types, _ = get_layer_types_and_kwargs(text_config)
            layers: list[Any] = []
            for layer_type in layer_types:
                if layer_type == "full_attention":
                    layers.append(
                        Int4KVLayer(group_size=group_size, residual_length=residual_length)
                    )
                elif layer_type == "linear_attention":
                    layers.append(
                        Int8StateLayer(
                            state_bits=state_bits, use_error_feedback=use_error_feedback
                        )
                    )
                else:
                    layers.append(DummyLayer())
            super().__init__(layers=layers)
            self.layer_types = list(layer_types)

        def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> Any:
            layer = self.layers[layer_idx]
            if not isinstance(layer, LinearAttentionCacheLayerMixin):
                raise ValueError(f"layer {layer_idx} is not linear attention")
            if isinstance(layer, Int8StateLayer):
                return layer.get_recurrent(state_idx)
            if layer.has_previous_state[state_idx]:
                return layer.recurrent_states[state_idx]
            return None

        def category_bytes(self) -> dict[str, int]:
            attn_kv = 0
            attn_scale = 0
            attn_residual = 0
            conv = 0
            state = 0
            other = 0
            for layer in self.layers:
                if isinstance(layer, Int4KVLayer):
                    if layer.is_initialized:
                        for quantized in (layer._quantized_keys, layer._quantized_values):
                            if quantized is None:
                                continue
                            packed, scale = quantized
                            attn_kv += packed.numel() * packed.element_size()
                            attn_scale += scale.numel() * scale.element_size()
                        if isinstance(layer.keys, torch.Tensor) and layer.keys.numel() > 0:
                            attn_residual += layer.keys.numel() * layer.keys.element_size()
                        if isinstance(layer.values, torch.Tensor) and layer.values.numel() > 0:
                            attn_residual += layer.values.numel() * layer.values.element_size()
                elif isinstance(layer, Int8StateLayer):
                    sb = layer.state_bytes()
                    state += (
                        sb["state_int8_bytes"]
                        + sb["state_scale_bytes"]
                        + sb["error_int8_bytes"]
                        + sb["error_scale_bytes"]
                        + sb["state_fp32_bytes"]
                    )
                    for i in range(layer.number_of_states):
                        if layer.is_conv_states_initialized[i]:
                            t = layer.conv_states[i]
                            conv += t.numel() * t.element_size()
                else:
                    other += 1
            return {
                "attention_kv_quantized_bytes": attn_kv,
                "attention_kv_scale_bytes": attn_scale,
                "attention_kv_residual_bytes": attn_residual,
                "recurrent_state_bytes": state,
                "conv_state_bytes": conv,
                "unclassified_layers": other,
                "total_bytes": attn_kv + attn_scale + attn_residual + state + conv,
            }

    def summarize_default_cache(cache: Any) -> dict[str, Any]:
        try:
            from plastic_core.harness.memory import summarize_cache

            summary = summarize_cache(cache)
            if hasattr(summary, "__dict__"):
                data = dict(summary.__dict__)
            elif isinstance(summary, dict):
                data = dict(summary)
            else:
                data = {"repr": repr(summary)}
            return data
        except Exception as exc:
            # Manual walk
            attn = state = conv = other = 0
            for layer in getattr(cache, "layers", []):
                keys = getattr(layer, "keys", None)
                values = getattr(layer, "values", None)
                if isinstance(keys, torch.Tensor):
                    attn += keys.numel() * keys.element_size()
                if isinstance(values, torch.Tensor):
                    attn += values.numel() * values.element_size()
                for state_dict, target in (
                    (getattr(layer, "recurrent_states", {}) or {}, "state"),
                    (getattr(layer, "conv_states", {}) or {}, "conv"),
                ):
                    for t in state_dict.values():
                        if isinstance(t, torch.Tensor):
                            if target == "state":
                                state += t.numel() * t.element_size()
                            else:
                                conv += t.numel() * t.element_size()
            return {
                "error": f"{type(exc).__name__}: {exc}",
                "attention_kv_bytes": attn,
                "recurrent_state_bytes": state,
                "conv_state_bytes": conv,
                "other_bytes": other,
                "total_bytes": attn + state + conv,
            }

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, use_kernels=False
        )
        .to("cuda")
        .eval()
    )
    hf_cache_vol.commit()
    resident = int(torch.cuda.memory_allocated(0))
    print("MODEL_LOADED", type(model).__name__, "resident_gb", round(resident / 1e9, 3))

    anchor_ids = tokenizer.encode(ANCHOR_TEXT, add_special_tokens=False)
    reps = (prompt_tokens + continuation_tokens + long_prompt_tokens) // len(anchor_ids) + 2
    full_stream = (anchor_ids * reps)[: prompt_tokens + continuation_tokens]
    prompt_ids = full_stream[:prompt_tokens]
    continuation_ids = full_stream[prompt_tokens : prompt_tokens + continuation_tokens]
    long_ids = (anchor_ids * reps)[:long_prompt_tokens]

    def build_cache(variant: str) -> Any:
        if variant == "default":
            return None
        if variant == "int4_kv_bf16_state":
            return HybridQuantCache(
                model.config,
                state_bits=16,
                group_size=kv_group_size,
                residual_length=residual_length,
            )
        if variant == "int4_kv_int8_state_ef":
            return HybridQuantCache(
                model.config,
                state_bits=8,
                group_size=kv_group_size,
                residual_length=residual_length,
            )
        if variant == "int4_kv_int8_state_noef":
            return HybridQuantCache(
                model.config,
                state_bits=8,
                use_error_feedback=False,
                group_size=kv_group_size,
                residual_length=residual_length,
            )
        raise ValueError(variant)

    def cache_bytes(cache: Any, variant: str) -> dict[str, Any]:
        if cache is None:
            return {}
        if variant == "default":
            return summarize_default_cache(cache)
        return cache.category_bytes()

    @torch.inference_mode()
    def run_variant(variant: str) -> dict[str, Any]:
        cache = build_cache(variant)
        ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        out = model(input_ids=ids, use_cache=True, cache=cache, logits_to_keep=1)
        if cache is None:
            cache = getattr(out, "cache", None)
            if cache is None:
                cache = getattr(out, "past_key_values", None)
        logits = out.logits[:, -1, :].float()
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"non-finite prefill logits for {variant}")
        bytes_1k = cache_bytes(cache, variant)

        # Greedy continuation tokens
        greedy_ids: list[int] = []
        next_id = int(torch.argmax(logits[0]).item())
        for _ in range(greedy_steps):
            greedy_ids.append(next_id)
            step_ids = torch.tensor([[next_id]], dtype=torch.long, device="cuda")
            step_out = model(
                input_ids=step_ids,
                use_cache=True,
                cache=cache,
                logits_to_keep=1,
            )
            step_logits = step_out.logits[:, -1, :].float()
            if not torch.isfinite(step_logits).all():
                raise RuntimeError(f"non-finite decode logits for {variant}")
            next_id = int(torch.argmax(step_logits[0]).item())

        # Teacher-forced continuation NLL
        cache_nll = build_cache(variant)
        ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        out = model(input_ids=ids, use_cache=True, cache=cache_nll, logits_to_keep=1)
        if cache_nll is None:
            cache_nll = getattr(out, "cache", None)
            if cache_nll is None:
                cache_nll = getattr(out, "past_key_values", None)
        logits = out.logits[:, -1, :].float()
        total_nll = 0.0
        for tok in continuation_ids:
            logprobs = F.log_softmax(logits, dim=-1)
            total_nll += -float(logprobs[0, tok].item())
            step_ids = torch.tensor([[tok]], dtype=torch.long, device="cuda")
            step_out = model(
                input_ids=step_ids,
                use_cache=True,
                cache=cache_nll,
                logits_to_keep=1,
            )
            logits = step_out.logits[:, -1, :].float()
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"non-finite NLL logits for {variant}")
        mean_nll = total_nll / len(continuation_ids)

        # 4k cache bytes (fresh cache, prefill only)
        long_cache = build_cache(variant)
        long_t = torch.tensor([long_ids], dtype=torch.long, device="cuda")
        long_out = model(
            input_ids=long_t,
            use_cache=True,
            cache=long_cache,
            logits_to_keep=1,
        )
        if long_cache is None:
            long_cache = getattr(long_out, "cache", None)
            if long_cache is None:
                long_cache = getattr(long_out, "past_key_values", None)
        if not torch.isfinite(long_out.logits[:, -1, :].float()).all():
            raise RuntimeError(f"non-finite long prefill logits for {variant}")
        bytes_4k = cache_bytes(long_cache, variant)

        return {
            "variant": variant,
            "greedy_token_ids": greedy_ids,
            "greedy_text": tokenizer.decode(greedy_ids, skip_special_tokens=True),
            "continuation_mean_nll": mean_nll,
            "cache_bytes_at_prompt": bytes_1k,
            "cache_bytes_at_long_prompt": bytes_4k,
        }

    variants = [
        "default",
        "int4_kv_bf16_state",
        "int4_kv_int8_state_ef",
        "int4_kv_int8_state_noef",
    ]
    results: dict[str, Any] = {}
    for variant in variants:
        torch.cuda.empty_cache()
        print("VARIANT_START", variant)
        results[variant] = run_variant(variant)
        print(
            "VARIANT_DONE",
            variant,
            "nll",
            round(results[variant]["continuation_mean_nll"], 4),
            "greedy",
            results[variant]["greedy_token_ids"][:4],
        )

    default_greedy = results["default"]["greedy_token_ids"]
    for variant in variants:
        greedy = results[variant]["greedy_token_ids"]
        matches = sum(1 for a, b in zip(greedy, default_greedy) if a == b)
        results[variant]["greedy_match_vs_default"] = matches / max(len(default_greedy), 1)

    return {
        "run_id": run_id,
        "model_id": model_id,
        "model_class": type(model).__name__,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "config": {
            "prompt_tokens": prompt_tokens,
            "long_prompt_tokens": long_prompt_tokens,
            "continuation_tokens": continuation_tokens,
            "greedy_steps": greedy_steps,
            "kv_bits": kv_bits,
            "kv_group_size": kv_group_size,
            "residual_length": residual_length,
            "variants": {
                "default": "bf16 KV + fp32 recurrent state (transformers default hybrid cache)",
                "int4_kv_bf16_state": "4-bit packed KV + bf16 recurrent state",
                "int4_kv_int8_state_ef": "4-bit packed KV + int8 recurrent state + int8 error feedback",
                "int4_kv_int8_state_noef": "4-bit packed KV + int8 recurrent state (no error feedback)",
            },
        },
        "resident_weight_bytes": resident,
        "results": results,
        "wall_seconds": time.time() - started,
    }


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen3.5-4B",
    prompt_tokens: int = 1024,
    long_prompt_tokens: int = 4096,
    continuation_tokens: int = 64,
    greedy_steps: int = 8,
) -> None:
    payload = run_hf_quant_cache_bench.remote(
        model_id,
        prompt_tokens,
        long_prompt_tokens,
        continuation_tokens,
        greedy_steps,
    )
    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{payload['run_id']}_hf_quant_cache_bench.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("HF_QUANT_CACHE_OK", json.dumps(
        {
            k: {
                "nll": v["continuation_mean_nll"],
                "greedy_match": v["greedy_match_vs_default"],
                "bytes_prompt": v["cache_bytes_at_prompt"].get("total_bytes")
                or v["cache_bytes_at_prompt"].get("total_cache_bytes"),
                "bytes_4k": v["cache_bytes_at_long_prompt"].get("total_bytes")
                or v["cache_bytes_at_long_prompt"].get("total_cache_bytes"),
            }
            for k, v in payload["results"].items()
        },
        indent=2,
    ))
    print("WROTE", out_path)


if __name__ == "__main__":
    app.run()
