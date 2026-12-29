import math
import unittest

from plastic_core.harness.memory import (
    CacheSummary,
    config_memory_model,
    dtype_str_to_bytes,
    fit_linear_growth,
    projected_quantized_memory,
    summarize_cache,
    summarize_model,
    tensor_nbytes,
)


class FakeTensor:
    """Minimal torch.Tensor stand-in for memory accounting tests."""

    def __init__(self, numel: int, element_size: int, dtype: str = "bfloat16"):
        self._numel = numel
        self._element_size = element_size
        self.dtype = dtype

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._element_size


class FakeLayer:
    def __init__(self, **attrs):
        for key, value in attrs.items():
            setattr(self, key, value)


class FakeCache:
    def __init__(self, layers=None, key_cache=None, value_cache=None):
        if layers is not None:
            self.layers = layers
        if key_cache is not None:
            self.key_cache = key_cache
        if value_cache is not None:
            self.value_cache = value_cache


QWEN35_4B_TEXT_CONFIG = {
    "num_hidden_layers": 32,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "hidden_size": 2560,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"]
    + ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"]
    + ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"]
    + ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"],
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "dtype": "bfloat16",
    "mamba_ssm_dtype": "float32",
}

QWEN3_4B_CONFIG = {
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_size": 2560,
    "dtype": "bfloat16",
}

# ibm-granite/granite-4.0-h-micro: 4 attention + 36 Mamba-2 layers, hidden 2048.
GRANITE_4B_H_MICRO_CONFIG = {
    "num_hidden_layers": 40,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "hidden_size": 2048,
    "layer_types": (
        ["mamba"] * 5
        + ["attention"]
        + ["mamba"] * 9
        + ["attention"]
        + ["mamba"] * 9
        + ["attention"]
        + ["mamba"] * 9
        + ["attention"]
        + ["mamba"] * 4
    ),
    "mamba_n_heads": 64,
    "mamba_n_groups": 1,
    "mamba_d_state": 128,
    "mamba_d_head": 64,
    "mamba_d_conv": 4,
    "mamba_expand": 2,
    "dtype": "bfloat16",
}

# ibm-granite/granite-4.0-micro: 40 dense attention layers, hidden 2560.
GRANITE_4B_MICRO_CONFIG = {
    "num_hidden_layers": 40,
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
    "hidden_size": 2560,
    "layer_types": ["attention"] * 40,
    "dtype": "bfloat16",
}


class TestConfigMemoryModel(unittest.TestCase):
    def test_qwen35_4b_layout(self):
        cfg = config_memory_model(QWEN35_4B_TEXT_CONFIG)
        self.assertEqual(cfg["n_full_attention_layers"], 8)
        self.assertEqual(cfg["n_linear_attention_layers"], 24)
        # 8 full-attn layers * 2 (K,V) * 4 kv heads * 256 head_dim * 2 bytes
        self.assertEqual(cfg["kv_bytes_per_token"], 8 * 2 * 4 * 256 * 2)
        self.assertEqual(cfg["kv_bytes_per_token"], 32768)
        # 24 linear layers * 32 value heads * 128 * 128 fp32 state
        self.assertEqual(cfg["recurrent_state_bytes"], 24 * 32 * 128 * 128 * 4)
        self.assertEqual(cfg["recurrent_state_bytes"], 50_331_648)
        # conv dim = 2 * (16*128) + (32*128) = 8192; kernel 4; bf16
        self.assertEqual(cfg["conv_state_bytes"], 24 * 8192 * 4 * 2)
        self.assertEqual(cfg["fixed_state_bytes"], cfg["recurrent_state_bytes"] + cfg["conv_state_bytes"])
        self.assertEqual(cfg["state_dtype_bytes"], 4)

    def test_multimodal_config_uses_text_config(self):
        nested = {"text_config": QWEN35_4B_TEXT_CONFIG, "vision_config": {"depth": 24}}
        cfg = config_memory_model(nested)
        self.assertEqual(cfg["kv_bytes_per_token"], 32768)
        self.assertEqual(cfg["n_linear_attention_layers"], 24)

    def test_pure_attention_config_defaults_layer_types(self):
        cfg = config_memory_model(QWEN3_4B_CONFIG)
        self.assertEqual(cfg["n_full_attention_layers"], 36)
        self.assertEqual(cfg["n_linear_attention_layers"], 0)
        self.assertEqual(cfg["kv_bytes_per_token"], 36 * 2 * 8 * 128 * 2)
        self.assertEqual(cfg["kv_bytes_per_token"], 147_456)
        self.assertEqual(cfg["recurrent_state_bytes"], 0)
        self.assertEqual(cfg["fixed_state_bytes"], 0)
        self.assertIsNone(cfg["linear_attention"])

    def test_head_dim_fallback_and_object_config(self):
        class Obj:
            num_hidden_layers = 2
            num_attention_heads = 4
            num_key_value_heads = 2
            hidden_size = 64  # head_dim = 16

        cfg = config_memory_model(Obj())
        self.assertEqual(cfg["full_attention"]["head_dim"], 16)
        self.assertEqual(cfg["kv_bytes_per_token"], 2 * 2 * 2 * 16 * 2)

    def test_rejects_bad_configs(self):
        with self.assertRaises(ValueError):
            config_memory_model({"num_hidden_layers": 0, "num_attention_heads": 4})
        with self.assertRaises(ValueError):
            config_memory_model(
                {"num_hidden_layers": 2, "num_attention_heads": 4, "layer_types": ["full_attention"]}
            )
        with self.assertRaises(ValueError):
            config_memory_model(
                {
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "layer_types": ["sliding_attention", "full_attention"],
                }
            )

    def test_granite_hybrid_mamba2_layout(self):
        cfg = config_memory_model(GRANITE_4B_H_MICRO_CONFIG)
        self.assertEqual(cfg["n_full_attention_layers"], 4)
        self.assertEqual(cfg["n_linear_attention_layers"], 36)
        # head_dim falls back to hidden_size // num_attention_heads = 64
        self.assertEqual(cfg["full_attention"]["head_dim"], 64)
        self.assertEqual(cfg["kv_bytes_per_token"], 4 * 2 * 8 * 64 * 2)
        self.assertEqual(cfg["kv_bytes_per_token"], 8192)
        self.assertEqual(cfg["linear_attention"]["family"], "mamba2")
        # 36 mamba layers * 64 heads * 64 head_dim * 128 d_state * fp32 default
        self.assertEqual(cfg["recurrent_state_bytes"], 36 * 64 * 64 * 128 * 4)
        # conv dim = 2*2048 + 2*1*128 = 4352; kernel 4; bf16
        self.assertEqual(cfg["conv_state_bytes"], 36 * 4352 * 4 * 2)

    def test_granite_dense_attention_layout(self):
        cfg = config_memory_model(GRANITE_4B_MICRO_CONFIG)
        self.assertEqual(cfg["n_full_attention_layers"], 40)
        self.assertEqual(cfg["n_linear_attention_layers"], 0)
        self.assertEqual(cfg["full_attention"]["head_dim"], 64)
        self.assertEqual(cfg["kv_bytes_per_token"], 40 * 2 * 8 * 64 * 2)
        self.assertEqual(cfg["kv_bytes_per_token"], 81920)
        self.assertEqual(cfg["fixed_state_bytes"], 0)
        self.assertIsNone(cfg["linear_attention"])

    def test_linear_only_needs_kv_fields_absent(self):
        cfg = config_memory_model(
            {
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "layer_types": ["linear_attention", "linear_attention"],
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_conv_kernel_dim": 4,
                "mamba_ssm_dtype": "bfloat16",
            }
        )
        self.assertEqual(cfg["kv_bytes_per_token"], 0)
        self.assertEqual(cfg["recurrent_state_bytes"], 2 * 2 * 8 * 8 * 2)
        self.assertIsNone(cfg["full_attention"])


class TestQuantizedProjection(unittest.TestCase):
    def test_4bit_kv_and_8bit_state_fractions(self):
        out = projected_quantized_memory(QWEN35_4B_TEXT_CONFIG, kv_bits=4, state_bits=8)
        self.assertEqual(out["kv_bytes_per_token"], 8 * 2 * 4 * 256 * 0.5)
        self.assertEqual(out["kv_fraction_of_baseline"], 0.25)  # 4 of 16 bits
        self.assertEqual(out["recurrent_state_bytes"], 24 * 32 * 128 * 128 * 1)
        self.assertEqual(out["recurrent_fraction_of_baseline"], 0.25)  # 8 of 32 bits
        # conv state stays bf16
        self.assertEqual(out["conv_state_bytes"], out["baseline"]["conv_state_bytes"])

    def test_6bit_state_keeps_kv_4bit(self):
        out = projected_quantized_memory(QWEN35_4B_TEXT_CONFIG, kv_bits=4, state_bits=6)
        self.assertEqual(out["recurrent_state_bytes"], 24 * 32 * 128 * 128 * 6 / 8)
        self.assertAlmostEqual(out["recurrent_fraction_of_baseline"], 6 / 32)

    def test_pure_attention_projection(self):
        out = projected_quantized_memory(QWEN3_4B_CONFIG, kv_bits=4)
        self.assertEqual(out["kv_bytes_per_token"], 147_456 / 4)
        self.assertIsNone(out["recurrent_fraction_of_baseline"])

    def test_rejects_nonpositive_bits(self):
        with self.assertRaises(ValueError):
            projected_quantized_memory(QWEN3_4B_CONFIG, kv_bits=0)

    def test_dtype_bytes(self):
        self.assertEqual(dtype_str_to_bytes("torch.bfloat16"), 2)
        self.assertEqual(dtype_str_to_bytes("float32"), 4)
        with self.assertRaises(ValueError):
            dtype_str_to_bytes("complex128")


class TestCacheSummary(unittest.TestCase):
    def test_mixed_hybrid_cache_layers(self):
        kv_key = FakeTensor(4 * 256 * 128, 2)  # 4 kv heads * head_dim 256 * 128 tokens
        kv_val = FakeTensor(4 * 256 * 128, 2)
        conv_state = FakeTensor(8192 * 4, 2)
        recurrent_state = FakeTensor(32 * 128 * 128, 4, dtype="float32")
        cache = FakeCache(
            layers=[
                FakeLayer(keys=kv_key, values=kv_val, is_initialized=True),
                FakeLayer(conv_states={0: conv_state}, recurrent_states={0: recurrent_state}),
                FakeLayer(conv_states={0: None}, recurrent_states={0: None}),
            ]
        )
        s = summarize_cache(cache)
        kv_expected = 2 * (4 * 256 * 128 * 2)
        self.assertEqual(s.attention_kv_bytes, kv_expected)
        self.assertEqual(s.recurrent_state_bytes, 32 * 128 * 128 * 4)
        self.assertEqual(s.conv_state_bytes, 8192 * 4 * 2)
        self.assertEqual(s.other_bytes, 0)
        self.assertEqual(s.total_bytes, kv_expected + 32 * 128 * 128 * 4 + 8192 * 4 * 2)
        self.assertEqual(s.n_attention_layers, 1)
        self.assertEqual(s.n_linear_layers, 1)
        self.assertEqual(s.n_cache_layers, 3)
        self.assertEqual(s.dtype_bytes["bfloat16"], kv_expected + 8192 * 4 * 2)
        self.assertEqual(s.dtype_bytes["float32"], 32 * 128 * 128 * 4)

    def test_unrecognized_cache_fields_go_to_other(self):
        stray = FakeTensor(100, 2)
        layer = FakeLayer(keys=None, values=None, my_extra={"buffer": stray})
        s = summarize_cache(FakeCache(layers=[layer]))
        self.assertEqual(s.other_bytes, 200)
        self.assertEqual(s.total_bytes, 200)
        self.assertEqual(s.attention_kv_bytes, 0)

    def test_legacy_key_value_lists(self):
        k = [FakeTensor(10, 2), FakeTensor(20, 2)]
        v = [FakeTensor(10, 2), FakeTensor(20, 2)]
        s = summarize_cache(FakeCache(key_cache=k, value_cache=v))
        self.assertEqual(s.attention_kv_bytes, 120)
        self.assertEqual(s.n_attention_layers, 2)
        self.assertEqual(s.total_bytes, 120)
        self.assertEqual(s.other_bytes, 0)

    def test_none_and_unknown_cache_object(self):
        self.assertEqual(summarize_cache(None), CacheSummary())
        # Unknown object with nested tensors is not dropped silently.
        t = FakeTensor(7, 4, dtype="float32")
        s = summarize_cache({"nested": [{"x": t}]})
        self.assertEqual(s.other_bytes, 28)
        self.assertEqual(s.total_bytes, 28)

    def test_same_tensor_shared_is_counted_once(self):
        shared = FakeTensor(10, 2)
        layer = FakeLayer(keys=shared, values=shared)
        s = summarize_cache(FakeCache(layers=[layer]))
        self.assertEqual(s.attention_kv_bytes, 20)


class TestModelSummary(unittest.TestCase):
    def test_parameters_and_buffers(self):
        p1 = FakeTensor(100, 2)
        p2 = FakeTensor(50, 4, dtype="float32")
        b1 = FakeTensor(10, 4, dtype="int64")

        class FakeModel:
            def named_parameters(self):
                return [("a.weight", p1), ("b.weight", p2)]

            def named_buffers(self):
                return [("counter", b1)]

        s = summarize_model(FakeModel())
        self.assertEqual(s["n_params"], 150)
        self.assertEqual(s["param_storage_bytes"], 200 + 200)
        self.assertEqual(s["n_buffers"], 10)
        self.assertEqual(s["buffer_storage_bytes"], 10 * 4)
        self.assertEqual(s["total_storage_bytes"], 400 + 40)
        self.assertEqual(s["by_dtype"]["bfloat16"]["param_storage_bytes"], 200)
        self.assertEqual(s["by_dtype"]["float32"]["param_storage_bytes"], 200)

    def test_tensor_nbytes_rejects_non_tensor(self):
        with self.assertRaises(TypeError):
            tensor_nbytes(123)


class TestFitLinearGrowth(unittest.TestCase):
    def test_exact_linear_fit(self):
        points = {1024: 32768 * 1024 + 1000, 4096: 32768 * 4096 + 1000, 8192: 32768 * 8192 + 1000}
        fit = fit_linear_growth(points)
        self.assertEqual(fit["slope_bytes_per_token"], 32768)
        self.assertEqual(fit["intercept_bytes"], 1000)
        self.assertEqual(fit["max_abs_residual_bytes"], 0)
        self.assertEqual(fit["lengths"], [1024, 4096, 8192])

    def test_nonlinearity_is_reported(self):
        points = {1: 10, 2: 20, 3: 35}
        fit = fit_linear_growth(points)
        self.assertGreater(fit["max_abs_residual_bytes"], 0)
        self.assertTrue(math.isclose(fit["slope_bytes_per_token"], 12.5))
        self.assertTrue(math.isclose(fit["intercept_bytes"], 65 / 3 - 25, rel_tol=1e-9))

    def test_rejects_bad_points(self):
        with self.assertRaises(ValueError):
            fit_linear_growth({1024: 100})


if __name__ == "__main__":
    unittest.main()
