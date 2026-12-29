"""Inspect the transformers 5.27.1 hybrid cache API and QuantizedCache support.

CPU-only probe in the Qwen3.5 capability image: dumps cache-layer class names/signatures,
the ``QuantizedCache`` validation source, the Qwen3.5-4B ``layer_types`` from its config,
and records the exact error when ``QuantizedCache`` is constructed for Qwen3.5-4B.

Run: modal run experiments/hf_quant_cache_probe.py
"""

from __future__ import annotations

import inspect
import json
import sys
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
app = modal.App("plastic-core-hf-cache-probe")


@app.function(
    image=image,
    timeout=15 * 60,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def inspect_cache_api() -> dict[str, Any]:
    import transformers
    import transformers.cache_utils as cu
    from transformers import AutoConfig

    class_names = [
        n
        for n in dir(cu)
        if ("Cache" in n or "Layer" in n) and inspect.isclass(getattr(cu, n))
    ]
    signatures: dict[str, str] = {}
    for name in class_names:
        obj = getattr(cu, name)
        entry: dict[str, str] = {}
        for method in (
            "update",
            "update_conv_state",
            "update_recurrent_state",
            "lazy_initialization",
        ):
            if hasattr(obj, method):
                try:
                    entry[method] = str(inspect.signature(getattr(obj, method)))
                except Exception as exc:
                    entry[method] = f"<error {type(exc).__name__}: {exc}>"
        signatures[name] = json.dumps(entry)

    quantized_cache_source = ""
    try:
        quantized_cache_source = inspect.getsource(cu.QuantizedCache)
    except Exception as exc:
        quantized_cache_source = f"<error {type(exc).__name__}: {exc}>"

    quantized_layer_source = ""
    try:
        quantized_layer_source = inspect.getsource(cu.QuantizedLayer)
    except Exception as exc:
        quantized_layer_source = f"<error {type(exc).__name__}: {exc}>"

    linear_layer_source = ""
    try:
        linear_layer_source = inspect.getsource(cu.LinearAttentionLayer)
    except Exception as exc:
        linear_layer_source = f"<error {type(exc).__name__}: {exc}>"

    combined_sources: dict[str, str] = {}
    for name in (
        "LinearAttentionAndFullAttentionLayer",
        "LinearAttentionCacheLayerMixin",
    ):
        if hasattr(cu, name):
            try:
                combined_sources[name] = inspect.getsource(getattr(cu, name))
            except Exception as exc:
                combined_sources[name] = f"<error {type(exc).__name__}: {exc}>"

    config_info: dict[str, Any] = {}
    quantized_cache_error: str | None = None
    try:
        config = AutoConfig.from_pretrained("Qwen/Qwen3.5-4B")
        text_config = config.get_text_config(decoder=True)
        config_info = {
            "model_type": getattr(config, "model_type", None),
            "text_model_type": getattr(text_config, "model_type", None),
            "num_hidden_layers": getattr(text_config, "num_hidden_layers", None),
            "layer_types": list(getattr(text_config, "layer_types", []) or []),
            "num_attention_heads": getattr(text_config, "num_attention_heads", None),
            "num_key_value_heads": getattr(text_config, "num_key_value_heads", None),
            "head_dim": getattr(text_config, "head_dim", None),
            "linear_num_value_heads": getattr(text_config, "linear_num_value_heads", None),
            "linear_num_key_heads": getattr(text_config, "linear_num_key_heads", None),
            "linear_key_head_dim": getattr(text_config, "linear_key_head_dim", None),
            "linear_value_head_dim": getattr(text_config, "linear_value_head_dim", None),
            "mamba_ssm_dtype": getattr(text_config, "mamba_ssm_dtype", None),
        }
        try:
            layer_types, kwargs = cu.get_layer_types_and_kwargs(text_config)
            config_info["get_layer_types_and_kwargs_types"] = list(layer_types)
            config_info["get_layer_types_and_kwargs_kwargs"] = [
                {k: str(v) for k, v in d.items()} for d in kwargs
            ]
        except Exception as exc:
            config_info["get_layer_types_error"] = f"{type(exc).__name__}: {exc}"
        for backend in ("fp8", "quanto", "hqq"):
            try:
                cu.QuantizedCache(backend=backend, config=config)
                config_info[f"quantized_cache_{backend}"] = "constructed"
            except Exception as exc:
                config_info[f"quantized_cache_{backend}"] = f"{type(exc).__name__}: {exc}"
                if backend == "fp8":
                    quantized_cache_error = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        config_info["config_error"] = f"{type(exc).__name__}: {exc}"

    return {
        "transformers_version": transformers.__version__,
        "class_names": class_names,
        "signatures": signatures,
        "quantized_cache_source": quantized_cache_source,
        "quantized_layer_source": quantized_layer_source,
        "linear_attention_layer_source": linear_layer_source,
        "combined_sources": combined_sources,
        "config_info": config_info,
        "quantized_cache_error": quantized_cache_error,
    }


@app.local_entrypoint()
def main() -> None:
    payload = inspect_cache_api.remote()
    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "hf_cache_api_probe.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("TRANSFORMERS", payload["transformers_version"])
    print("CLASSES", payload["class_names"])
    print("CONFIG_INFO", json.dumps(payload["config_info"], indent=2))
    print("QUANTIZED_CACHE_ERROR", payload["quantized_cache_error"])
    print("WROTE", out_path)


if __name__ == "__main__":
    app.run()
