"""CPU unit tests for Exl3Config checkpoint scanning and method dispatch."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

import vllm_exl3
from vllm_exl3.config import Exl3Config, Exl3LinearMethod, _load_weight_map


class _DummyLinear(LinearBase):
    def __init__(self):
        torch.nn.Module.__init__(self)


def test_load_weight_map_sharded_index():
    with tempfile.TemporaryDirectory() as tmp:
        index_path = Path(tmp) / "model.safetensors.index.json"
        expected = {
            "model.layers.0.self_attn.q_proj.trellis": "model-00001-of-00002.safetensors",
            "model.layers.0.self_attn.q_proj.suh": "model-00001-of-00002.safetensors",
            "model.layers.0.self_attn.q_proj.svh": "model-00001-of-00002.safetensors",
        }
        index_path.write_text(json.dumps({"weight_map": expected}))

        weight_map, source = _load_weight_map(tmp)
        assert weight_map == expected
        assert source == str(index_path)


def test_load_weight_map_single_safetensors():
    with tempfile.TemporaryDirectory() as tmp:
        st_path = Path(tmp) / "model.safetensors"
        save_file(
            {
                "model.layers.0.self_attn.q_proj.trellis": torch.zeros((2, 2), dtype=torch.int16),
                "model.layers.0.self_attn.q_proj.suh": torch.zeros((16,), dtype=torch.float16),
                "model.layers.0.self_attn.q_proj.svh": torch.zeros((16,), dtype=torch.float16),
                "model.layers.0.self_attn.k_proj.trellis": torch.zeros((2, 2), dtype=torch.int16),
                "model.layers.0.self_attn.k_proj.suh": torch.zeros((16,), dtype=torch.float16),
                "model.layers.0.self_attn.k_proj.svh": torch.zeros((16,), dtype=torch.float16),
                "model.layers.0.self_attn.v_proj.trellis": torch.zeros((2, 2), dtype=torch.int16),
                "model.layers.0.self_attn.v_proj.suh": torch.zeros((16,), dtype=torch.float16),
                "model.layers.0.self_attn.v_proj.svh": torch.zeros((16,), dtype=torch.float16),
                "model.layers.0.linear_attn.in_proj_a.weight": torch.zeros((4, 4), dtype=torch.float16),
                "model.layers.0.linear_attn.in_proj_b.weight": torch.zeros((4, 4), dtype=torch.float16),
                "model.embed_tokens.trellis": torch.zeros((4, 17), dtype=torch.int16),
                "model.embed_tokens.signs": torch.zeros((1, 256), dtype=torch.float16),
            },
            str(st_path),
        )

        cfg = Exl3Config({"bits": 3.3, "head_bits": 6})
        cfg.maybe_update_config(tmp)

        assert cfg.quantized_embedding is True
        assert set(cfg.suffixes) == {"q_proj", "k_proj", "v_proj"}

        layer = _DummyLinear()
        assert isinstance(cfg.get_quant_method(layer, "model.layers.0.self_attn.qkv_proj"), Exl3LinearMethod)
        assert isinstance(cfg.get_quant_method(layer, "model.layers.0.linear_attn.in_proj_ba"), UnquantizedLinearMethod)


def test_load_weight_map_missing_raises():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            _load_weight_map(tmp)
        except ValueError as e:
            assert "no safetensors checkpoint found" in str(e)
        else:
            raise AssertionError("Expected ValueError for empty directory")


def test_register_is_idempotent():
    vllm_exl3.register()
    vllm_exl3.register()


if __name__ == "__main__":
    test_load_weight_map_sharded_index()
    test_load_weight_map_single_safetensors()
    test_load_weight_map_missing_raises()
    test_register_is_idempotent()
    print("ALL CONFIG TESTS PASSED")
