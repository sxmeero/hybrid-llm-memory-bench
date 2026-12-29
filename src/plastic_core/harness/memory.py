"""Memory accounting for frozen backbones and their inference caches.

Normative definitions live in ``docs/memory_efficiency_report.md``.  This module is
framework-light on purpose: tensors are duck-typed via ``numel()`` / ``element_size()``
so the accounting math is unit-testable without importing torch, and the same helpers
work on real torch tensors on Modal.

Categories:
- ``attention_kv_bytes``: stored key/value cache of full-attention layers (grows with context);
- ``recurrent_state_bytes``: fixed delta-rule state of linear-attention layers (constant);
- ``conv_state_bytes``: fixed short-convolution state of linear-attention layers (constant);
- ``other_bytes``: anything else found on the cache object (reported, never silently dropped).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

_DTYPE_BYTES = {
    "float32": 4,
    "torch.float32": 4,
    "float16": 2,
    "torch.float16": 2,
    "bfloat16": 2,
    "torch.bfloat16": 2,
    "int8": 1,
    "torch.int8": 1,
    "uint8": 1,
    "torch.uint8": 1,
}


def is_tensor(value: Any) -> bool:
    """True for torch.Tensor-like objects (numel/element_size/dtype)."""
    return (
        hasattr(value, "numel")
        and hasattr(value, "element_size")
        and hasattr(value, "dtype")
        and callable(getattr(value, "numel"))
        and callable(getattr(value, "element_size"))
    )


def tensor_nbytes(value: Any) -> int:
    """Exact storage bytes of a tensor (numel * element_size)."""
    if not is_tensor(value):
        raise TypeError(f"expected a tensor-like object, got {type(value).__name__}")
    nbytes = int(value.numel()) * int(value.element_size())
    if nbytes < 0:
        raise ValueError(f"tensor reported negative storage bytes: {nbytes}")
    return nbytes


def dtype_name(value: Any) -> str:
    return str(getattr(value, "dtype", "unknown"))


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    """Read a field from a config object or plain mapping."""
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def get_text_config(config: Any) -> Any:
    """Return the text sub-config for multimodal configs, else the config itself."""
    text_config = _cfg_get(config, "text_config")
    return text_config if text_config is not None else config


def dtype_str_to_bytes(dtype: Any) -> int:
    """Bytes per element for a dtype name or torch.dtype (handles 'torch.' prefix)."""
    name = str(dtype)
    if name in _DTYPE_BYTES:
        return _DTYPE_BYTES[name]
    short = name.rsplit(".", 1)[-1]
    if short in _DTYPE_BYTES:
        return _DTYPE_BYTES[short]
    raise ValueError(f"unsupported dtype for memory accounting: {name!r}")


def _model_dtype_bytes(text_config: Any, default: int = 2) -> int:
    raw = _cfg_get(text_config, "dtype", None) or _cfg_get(text_config, "torch_dtype", None)
    if raw is None:
        return default
    return dtype_str_to_bytes(raw)


def _state_dtype_bytes(text_config: Any, default: int = 4) -> int:
    raw = _cfg_get(text_config, "mamba_ssm_dtype", None)
    if raw is None:
        return default
    return dtype_str_to_bytes(raw)


def config_memory_model(
    config: Any,
    *,
    model_dtype_bytes: int | None = None,
    state_dtype_bytes: int | None = None,
) -> dict[str, Any]:
    """Analytic cache layout/size of a backbone from its HF config (no weights loaded).

    Supports pure full-attention configs (Qwen3) and hybrid full + Gated DeltaNet
    configs (Qwen3.5).  ``layer_types`` defaults to all full attention when absent.
    Returns bytes-per-token for the growing KV cache and fixed bytes for linear-attention
    convolutions and recurrent state, plus the per-layer shapes used for quantization
    projections.
    """
    text = get_text_config(config)
    num_layers = int(_cfg_get(text, "num_hidden_layers"))
    if num_layers <= 0:
        raise ValueError(f"num_hidden_layers must be > 0, got {num_layers}")

    layer_types = _cfg_get(text, "layer_types", None)
    if layer_types is None:
        layer_types = ["full_attention"] * num_layers
    layer_types = list(layer_types)
    if len(layer_types) != num_layers:
        raise ValueError(
            f"layer_types length {len(layer_types)} != num_hidden_layers {num_layers}"
        )
    # Granite 4.0 configs use "attention" / "mamba"; transformers normalizes them to
    # "full_attention" / "linear_attention" on load. Accept both spellings here.
    _layer_type_alias = {"attention": "full_attention", "mamba": "linear_attention"}
    layer_types = [_layer_type_alias.get(lt, lt) for lt in layer_types]
    unknown = set(layer_types) - {"full_attention", "linear_attention"}
    if unknown:
        raise ValueError(f"unsupported layer types: {sorted(unknown)}")

    n_full = sum(1 for lt in layer_types if lt == "full_attention")
    n_linear = sum(1 for lt in layer_types if lt == "linear_attention")

    full: dict[str, Any] | None = None
    if n_full:
        num_attention_heads = int(_cfg_get(text, "num_attention_heads"))
        num_kv_heads = int(_cfg_get(text, "num_key_value_heads", num_attention_heads))
        head_dim = int(_cfg_get(text, "head_dim", int(_cfg_get(text, "hidden_size")) // num_attention_heads))
        full = {
            "layers": n_full,
            "num_attention_heads": num_attention_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
        }

    linear: dict[str, Any] | None = None
    if n_linear:
        if _cfg_get(text, "linear_num_value_heads", None) is not None:
            # Qwen3.5 Gated DeltaNet layout.
            num_v_heads = int(_cfg_get(text, "linear_num_value_heads"))
            num_k_heads = int(_cfg_get(text, "linear_num_key_heads"))
            key_head_dim = int(_cfg_get(text, "linear_key_head_dim"))
            value_head_dim = int(_cfg_get(text, "linear_value_head_dim"))
            conv_kernel_dim = int(_cfg_get(text, "linear_conv_kernel_dim"))
            key_dim = num_k_heads * key_head_dim
            value_dim = num_v_heads * value_head_dim
            conv_dim = 2 * key_dim + value_dim
            recurrent_elems_per_layer = num_v_heads * key_head_dim * value_head_dim
            conv_elems_per_layer = conv_dim * conv_kernel_dim
            linear = {
                "family": "gated_deltanet",
                "layers": n_linear,
                "num_key_heads": num_k_heads,
                "num_value_heads": num_v_heads,
                "key_head_dim": key_head_dim,
                "value_head_dim": value_head_dim,
                "conv_kernel_dim": conv_kernel_dim,
                "conv_dim": conv_dim,
                "recurrent_elems_per_layer": recurrent_elems_per_layer,
                "conv_elems_per_layer": conv_elems_per_layer,
            }
        elif _cfg_get(text, "mamba_n_heads", None) is not None:
            # Granite 4.0 Mamba-2 layout: state (n_heads, d_head, d_state) per layer;
            # conv state is (expand * hidden + 2 * n_groups * d_state) x d_conv.
            mamba_n_heads = int(_cfg_get(text, "mamba_n_heads"))
            mamba_d_state = int(_cfg_get(text, "mamba_d_state"))
            mamba_expand = int(_cfg_get(text, "mamba_expand", 2))
            hidden_size = int(_cfg_get(text, "hidden_size"))
            raw_head = _cfg_get(text, "mamba_d_head", "auto")
            if raw_head in (None, "auto"):
                mamba_d_head = (mamba_expand * hidden_size) // mamba_n_heads
            else:
                mamba_d_head = int(raw_head)
            mamba_n_groups = int(_cfg_get(text, "mamba_n_groups", 1))
            mamba_d_conv = int(_cfg_get(text, "mamba_d_conv", 4))
            intermediate = mamba_expand * hidden_size
            conv_dim = intermediate + 2 * mamba_n_groups * mamba_d_state
            recurrent_elems_per_layer = mamba_n_heads * mamba_d_head * mamba_d_state
            conv_elems_per_layer = conv_dim * mamba_d_conv
            linear = {
                "family": "mamba2",
                "layers": n_linear,
                "num_heads": mamba_n_heads,
                "head_dim": mamba_d_head,
                "d_state": mamba_d_state,
                "n_groups": mamba_n_groups,
                "conv_kernel_dim": mamba_d_conv,
                "conv_dim": conv_dim,
                "recurrent_elems_per_layer": recurrent_elems_per_layer,
                "conv_elems_per_layer": conv_elems_per_layer,
            }
        else:
            raise ValueError(
                "linear_attention layers present but config has neither Qwen3.5 linear_* "
                "nor Mamba-2 mamba_* fields"
            )

    kv_dtype = int(model_dtype_bytes) if model_dtype_bytes is not None else _model_dtype_bytes(text, 2)
    state_dtype = int(state_dtype_bytes) if state_dtype_bytes is not None else _state_dtype_bytes(text, 4)
    conv_dtype = int(model_dtype_bytes) if model_dtype_bytes is not None else _model_dtype_bytes(text, 2)

    kv_bytes_per_token = 0
    if full is not None:
        # Two tensors (K and V) per full-attention layer per token.
        kv_bytes_per_token = (
            n_full * 2 * full["num_key_value_heads"] * full["head_dim"] * kv_dtype
        )
    recurrent_state_bytes = 0
    conv_state_bytes = 0
    if linear is not None:
        recurrent_state_bytes = (
            n_linear * linear["recurrent_elems_per_layer"] * state_dtype
        )
        conv_state_bytes = n_linear * linear["conv_elems_per_layer"] * conv_dtype

    return {
        "num_hidden_layers": num_layers,
        "n_full_attention_layers": n_full,
        "n_linear_attention_layers": n_linear,
        "kv_dtype_bytes": kv_dtype,
        "state_dtype_bytes": state_dtype,
        "conv_dtype_bytes": conv_dtype,
        "full_attention": full,
        "linear_attention": linear,
        "kv_bytes_per_token": kv_bytes_per_token,
        "recurrent_state_bytes": recurrent_state_bytes,
        "conv_state_bytes": conv_state_bytes,
        "fixed_state_bytes": recurrent_state_bytes + conv_state_bytes,
    }


def projected_quantized_memory(
    config: Any,
    *,
    kv_bits: int | None = None,
    state_bits: int | None = None,
    model_dtype_bytes: int | None = None,
    state_dtype_bytes: int | None = None,
) -> dict[str, Any]:
    """Project cache bytes for quantized KV / recurrent state.

    KV projection: every full-attention K/V element stored at ``kv_bits`` (block/per-head
    scale overhead excluded -> lower bound).  Recurrent-state projection: every delta-rule
    state element stored at ``state_bits``; conv states stay at the model dtype (the
    harness does not quantize conv state).  Fractions are relative to the bf16/fp32
    baseline returned by ``config_memory_model``.
    """
    base = config_memory_model(
        config, model_dtype_bytes=model_dtype_bytes, state_dtype_bytes=state_dtype_bytes
    )
    out: dict[str, Any] = {"baseline": base}
    kv_bits = base["kv_dtype_bytes"] * 8 if kv_bits is None else int(kv_bits)
    state_bits = base["state_dtype_bytes"] * 8 if state_bits is None else int(state_bits)
    if kv_bits <= 0 or state_bits <= 0:
        raise ValueError("kv_bits and state_bits must be > 0")

    kv_bytes_per_token = (
        base["n_full_attention_layers"]
        * 2
        * (base["full_attention"]["num_key_value_heads"] if base["full_attention"] else 0)
        * (base["full_attention"]["head_dim"] if base["full_attention"] else 0)
        * kv_bits
        / 8
    )
    if base["linear_attention"] is not None:
        linear = base["linear_attention"]
        recurrent_state_bytes = (
            base["n_linear_attention_layers"]
            * linear["recurrent_elems_per_layer"]
            * state_bits
            / 8
        )
    else:
        recurrent_state_bytes = 0.0
    conv_state_bytes = base["conv_state_bytes"]

    base_kv = base["kv_bytes_per_token"]
    base_rec = base["recurrent_state_bytes"]
    out.update(
        {
            "kv_bits": kv_bits,
            "state_bits": state_bits,
            "kv_bytes_per_token": kv_bytes_per_token,
            "recurrent_state_bytes": recurrent_state_bytes,
            "conv_state_bytes": conv_state_bytes,
            "fixed_state_bytes": recurrent_state_bytes + conv_state_bytes,
            "kv_fraction_of_baseline": (kv_bytes_per_token / base_kv) if base_kv > 0 else None,
            "recurrent_fraction_of_baseline": (
                recurrent_state_bytes / base_rec if base_rec > 0 else None
            ),
            "note": "lower bound: excludes per-group quantization scales/zero-points and kernel workspace",
        }
    )
    return out


@dataclass
class CacheSummary:
    total_bytes: int = 0
    attention_kv_bytes: int = 0
    recurrent_state_bytes: int = 0
    conv_state_bytes: int = 0
    other_bytes: int = 0
    n_cache_layers: int = 0
    n_attention_layers: int = 0
    n_linear_layers: int = 0
    dtype_bytes: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_bytes": self.total_bytes,
            "attention_kv_bytes": self.attention_kv_bytes,
            "recurrent_state_bytes": self.recurrent_state_bytes,
            "conv_state_bytes": self.conv_state_bytes,
            "other_bytes": self.other_bytes,
            "n_cache_layers": self.n_cache_layers,
            "n_attention_layers": self.n_attention_layers,
            "n_linear_layers": self.n_linear_layers,
            "dtype_bytes": dict(self.dtype_bytes),
        }


def _iter_tensors(obj: Any, *, depth: int = 3, _seen: set[int] | None = None):
    """Yield tensor-like values nested in mappings/sequences/objects up to ``depth``."""
    seen = _seen if _seen is not None else set()
    if obj is None or id(obj) in seen:
        return
    seen.add(id(obj))
    if is_tensor(obj):
        yield obj
        return
    if depth <= 0:
        return
    if isinstance(obj, Mapping):
        for value in obj.values():
            yield from _iter_tensors(value, depth=depth - 1, _seen=seen)
        return
    if isinstance(obj, (list, tuple, set)):
        for value in obj:
            yield from _iter_tensors(value, depth=depth - 1, _seen=seen)
        return
    if hasattr(obj, "__dict__"):
        for value in vars(obj).values():
            yield from _iter_tensors(value, depth=depth - 1, _seen=seen)


def _add(summary: CacheSummary, tensor: Any, category: str, seen: set[int]) -> None:
    if not is_tensor(tensor) or id(tensor) in seen:
        return
    seen.add(id(tensor))
    nbytes = tensor_nbytes(tensor)
    summary.total_bytes += nbytes
    if category == "attention_kv":
        summary.attention_kv_bytes += nbytes
    elif category == "recurrent_state":
        summary.recurrent_state_bytes += nbytes
    elif category == "conv_state":
        summary.conv_state_bytes += nbytes
    else:
        summary.other_bytes += nbytes
    name = dtype_name(tensor)
    summary.dtype_bytes[name] = summary.dtype_bytes.get(name, 0) + nbytes


def summarize_cache(cache: Any) -> CacheSummary:
    """Sum stored bytes by category from a transformers cache object.

    Supports transformers >= 5 ``Cache`` (``cache.layers`` with ``keys``/``values`` for
    full attention and ``conv_states``/``recurrent_states`` dicts for linear attention),
    legacy 4.x ``key_cache``/``value_cache`` lists, and falls back to generic tensor
    traversal so unknown cache fields land in ``other_bytes`` instead of being dropped.
    """
    summary = CacheSummary()
    if cache is None:
        return summary

    layers = getattr(cache, "layers", None)
    if layers:
        for layer in layers:
            summary.n_cache_layers += 1
            seen: set[int] = set()
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            before = summary.attention_kv_bytes
            _add(summary, keys, "attention_kv", seen)
            _add(summary, values, "attention_kv", seen)
            if summary.attention_kv_bytes > before:
                summary.n_attention_layers += 1
            conv_states = getattr(layer, "conv_states", None)
            rec_states = getattr(layer, "recurrent_states", None)
            before_linear = summary.recurrent_state_bytes + summary.conv_state_bytes
            for tensor in _iter_tensors(conv_states, depth=2):
                _add(summary, tensor, "conv_state", seen)
            for tensor in _iter_tensors(rec_states, depth=2):
                _add(summary, tensor, "recurrent_state", seen)
            if summary.recurrent_state_bytes + summary.conv_state_bytes > before_linear:
                summary.n_linear_layers += 1
            for value in vars(layer).values():
                for tensor in _iter_tensors(value, depth=2):
                    _add(summary, tensor, "other", seen)
        return summary

    legacy_keys = getattr(cache, "key_cache", None)
    legacy_values = getattr(cache, "value_cache", None)
    if legacy_keys is not None or legacy_values is not None:
        seen = set()
        k_list = list(legacy_keys or [])
        v_list = list(legacy_values or [])
        summary.n_cache_layers = max(len(k_list), len(v_list))
        summary.n_attention_layers = summary.n_cache_layers
        for tensor in k_list:
            _add(summary, tensor, "attention_kv", seen)
        for tensor in v_list:
            _add(summary, tensor, "attention_kv", seen)
        return summary

    seen = set()
    for tensor in _iter_tensors(cache, depth=4):
        _add(summary, tensor, "other", seen)
    return summary


def summarize_model(model: Any) -> dict[str, Any]:
    """Logical parameter/buffer storage of a model (module-level tensor accounting).

    For quantized modules this may exclude auxiliary quantization state tensors; treat
    ``torch.cuda.memory_allocated()`` as the authoritative resident-byte measure.
    """
    if not hasattr(model, "named_parameters"):
        raise TypeError(f"expected a torch-like module, got {type(model).__name__}")
    by_dtype: dict[str, dict[str, int]] = {}

    def _add_groups(iterator, group: str) -> tuple[int, int]:
        count = 0
        nbytes_total = 0
        for _, tensor in iterator:
            nbytes = tensor_nbytes(tensor)
            n_params = int(tensor.numel())
            entry = by_dtype.setdefault(
                dtype_name(tensor), {"n_params": 0, "param_storage_bytes": 0, "buffer_storage_bytes": 0}
            )
            entry["n_params"] += n_params
            entry[f"{group}_storage_bytes"] += nbytes
            count += n_params
            nbytes_total += nbytes
        return count, nbytes_total

    param_count, param_bytes = _add_groups(model.named_parameters(), "param")
    buffer_count = 0
    buffer_bytes = 0
    if hasattr(model, "named_buffers"):
        buffer_count, buffer_bytes = _add_groups(model.named_buffers(), "buffer")
    return {
        "n_params": param_count,
        "param_storage_bytes": param_bytes,
        "n_buffers": buffer_count,
        "buffer_storage_bytes": buffer_bytes,
        "total_storage_bytes": param_bytes + buffer_bytes,
        "by_dtype": by_dtype,
    }


def fit_linear_growth(points: Mapping[int, int | float]) -> dict[str, Any]:
    """Least-squares fit ``bytes = slope * length + intercept`` over context lengths.

    Used to split cache bytes into a growing per-token component (attention KV) and a
    fixed component (recurrent/conv state).  Reports the worst absolute residual so
    non-linear cache behaviour is visible instead of silently averaged.
    """
    if len(points) < 2:
        raise ValueError(f"need at least 2 (length, bytes) points, got {len(points)}")
    xs = sorted(int(k) for k in points)
    if len(set(xs)) != len(xs):
        raise ValueError("duplicate context lengths in points")
    ys = [float(points[x]) for x in xs]
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0:
        raise ValueError("context lengths must not all be identical")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
    intercept = mean_y - slope * mean_x
    residuals = [y - (slope * x + intercept) for x, y in zip(xs, ys)]
    return {
        "lengths": xs,
        "n_points": n,
        "slope_bytes_per_token": slope,
        "intercept_bytes": intercept,
        "max_abs_residual_bytes": max(abs(r) for r in residuals),
    }
