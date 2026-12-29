"""Unit tests for the text-only loader's compressed-tensors ignore-path mirror."""

from __future__ import annotations

import pytest

from plastic_core.backbone.hf_loader import (
    fake_quantize_rows,
    mirror_text_ignore_paths,
    quantize_embedding_weights,
)


def test_mirror_text_ignore_paths_adds_text_prefix_and_keeps_original() -> None:
    qcfg = {
        "quant_method": "compressed-tensors",
        "ignore": [
            "lm_head",
            "model.language_model.layers.0.linear_attn.in_proj_a",
            "model.visual.blocks.0.attn.qkv",
        ],
    }
    out = mirror_text_ignore_paths(qcfg)
    assert out["quant_method"] == "compressed-tensors"
    assert out["ignore"] == sorted(
        [
            "lm_head",
            "model.language_model.layers.0.linear_attn.in_proj_a",
            "model.layers.0.linear_attn.in_proj_a",
            "model.visual.blocks.0.attn.qkv",
        ]
    )
    # Input must not be mutated.
    assert len(qcfg["ignore"]) == 3


def test_mirror_text_ignore_paths_handles_missing_ignore() -> None:
    out = mirror_text_ignore_paths({"quant_method": "compressed-tensors"})
    assert out["ignore"] == []
    out_none = mirror_text_ignore_paths({"ignore": None})
    assert out_none["ignore"] == []


def test_fake_quantize_rows_int4_and_int8_roundtrip() -> None:
    torch = pytest.importorskip("torch")
    w = torch.tensor([[0.0, 1.0, -2.0, 0.5], [0.25, -0.5, 0.75, -1.0]], dtype=torch.bfloat16)
    original = w.clone()
    q4 = fake_quantize_rows(w, 4)
    q8 = fake_quantize_rows(w, 8)
    assert q4.dtype == w.dtype and q4.shape == w.shape
    assert q8.dtype == w.dtype and q8.shape == w.shape
    assert torch.equal(w, original)
    assert torch.isfinite(q4).all() and torch.isfinite(q8).all()
    # Row extrema map to the quantization range; int8 reconstruction is tighter than int4.
    assert torch.isclose(q4[1].float().abs().max(), torch.tensor(1.0), atol=0.05)
    assert (q8 - w).float().abs().max() <= (q4 - w).float().abs().max() + 1e-6


def test_fake_quantize_rows_rejects_bad_bits_and_handles_zero_rows() -> None:
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError):
        fake_quantize_rows(torch.ones(2, 2), 2)
    z = torch.zeros(2, 3)
    out = fake_quantize_rows(z, 4)
    assert torch.equal(out, z)


def test_quantize_embedding_weights_dedupes_tied_weights() -> None:
    torch = pytest.importorskip("torch")
    class TiedLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(3, 4)
            self.head = torch.nn.Linear(4, 3, bias=False)
            self.head.weight = self.embed.weight

        def get_input_embeddings(self):
            return self.embed

        def get_output_embeddings(self):
            return self.head

    model = TiedLM()
    with torch.no_grad():
        model.embed.weight.copy_(torch.tensor([[0.0, 0.2, -0.4, 0.8], [1.0, -0.6, 0.3, 0.1], [0.0, 0.0, 0.0, 0.0]]))
    before = model.embed.weight.detach().clone()
    touched = quantize_embedding_weights(model, 4)
    assert touched == 1
    assert model.head.weight is model.embed.weight
    assert not torch.equal(model.embed.weight, before)
    assert torch.isfinite(model.embed.weight).all()
    assert torch.equal(model.embed.weight[2], torch.zeros(4))
