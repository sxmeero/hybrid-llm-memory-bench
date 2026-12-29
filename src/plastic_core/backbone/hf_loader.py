"""Shared text-only Hugging Face backbone loader for the memory-first experiments.

``AutoModelForCausalLM`` resolves Qwen3.5 checkpoints to the text-only
``Qwen3_5ForCausalLM`` (ignoring ``model.visual.*`` / ``mtp.*``), which is the
resident-weight path measured by ``experiments/mem_profile.py``.  Hub kernels
are disabled (``use_kernels=False``) because stale cached ``kernels-community/*``
repos are not version-matched; production kernels are opt-in via the ``fla``
backend image in the profiling runner.
"""

from __future__ import annotations

from typing import Any


def mirror_text_ignore_paths(quantization_config: dict[str, Any]) -> dict[str, Any]:
    """Mirror VLM-prefixed compressed-tensors ``ignore`` paths to the text-only prefix.

    Qwen3.5 AWQ checkpoints list ignored modules under ``model.language_model.*`` while
    ``AutoModelForCausalLM`` resolves the text-only class whose modules live under
    ``model.*``. Without the mirror, those modules are expected as packed quantized weights
    and forward fails. Quantization math is unchanged; only the ignore set is widened.
    """
    qcfg = dict(quantization_config)
    ignore = list(qcfg.get("ignore") or [])
    mirrored = [p.replace("model.language_model.", "model.", 1) for p in ignore]
    qcfg["ignore"] = sorted(set(ignore + mirrored))
    return qcfg


def fake_quantize_rows(weight: Any, bits: int) -> Any:
    """Symmetric per-row fake quantization (returns a new tensor; input untouched)."""
    import torch

    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    maxq = 7.0 if bits == 4 else 127.0
    w = weight.detach().float()
    scale = (w.abs().amax(dim=1, keepdim=True).clamp(min=torch.finfo(torch.float32).tiny) / maxq)
    q = torch.round(w / scale).clamp(-maxq, maxq)
    return (q * scale).to(weight.dtype)


def quantize_embedding_weights(model: Any, bits: int) -> int:
    """Fake-quantize input/output embedding matrices per row; returns tensors touched."""
    import torch

    touched = 0
    seen: set[int] = set()
    modules = [model.get_input_embeddings(), model.get_output_embeddings()]
    with torch.no_grad():
        for module in modules:
            if module is None or not hasattr(module, "weight"):
                continue
            weight = module.weight
            if id(weight) in seen:
                continue
            seen.add(id(weight))
            weight.data.copy_(fake_quantize_rows(weight.data, bits))
            touched += 1
    return touched


def load_text_lm(
    model_id: str,
    quantize_weights: str = "none",
    quantize_embeddings: str = "none",
) -> tuple[Any, Any]:
    """Load tokenizer + text-only causal LM on CUDA (bfloat16, 4-bit NF4, or AWQ).

    ``quantize_embeddings`` in {"none", "int8", "int4"} fake-quantizes the input/output
    embedding matrices per row after loading (accuracy probe for weight-size reduction;
    HF storage stays bf16, so this measures the accuracy impact, not memory).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if quantize_weights not in {"none", "nf4", "awq"}:
        raise ValueError(
            f"quantize_weights must be 'none', 'nf4' or 'awq', got {quantize_weights!r}"
        )
    if quantize_embeddings not in {"none", "int8", "int4"}:
        raise ValueError(
            f"quantize_embeddings must be 'none', 'int8' or 'int4', got {quantize_embeddings!r}"
        )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    kwargs: dict[str, Any] = {"use_kernels": False}
    if quantize_weights == "nf4":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=False,
        )
        kwargs["device_map"] = {"": "cuda:0"}
    elif quantize_weights == "awq":
        # Checkpoint carries its own compressed-tensors quantization_config. Its
        # ``ignore`` paths use the VLM module prefix (``model.language_model.*``),
        # while AutoModelForCausalLM resolves Qwen3.5 to the text-only class whose
        # modules live under ``model.*``. Mirror the ignore paths so the same
        # modules stay unquantized instead of expecting packed weights.
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_id)
        qcfg = getattr(config, "quantization_config", None)
        if isinstance(qcfg, dict):
            config.quantization_config = mirror_text_ignore_paths(qcfg)
        kwargs["config"] = config
        kwargs["dtype"] = torch.bfloat16
        kwargs["device_map"] = {"": "cuda:0"}
    else:
        kwargs["dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if quantize_weights == "none":
        model = model.to("cuda")
    if quantize_embeddings != "none":
        bits = 8 if quantize_embeddings == "int8" else 4
        touched = quantize_embedding_weights(model, bits)
        print("EMBEDDINGS_FAKE_QUANT", quantize_embeddings, "tensors", touched)
    model.eval()
    return tokenizer, model
