"""VoxCPM2Model.from_local loads the same weights while keeping host RAM low (#261).

Uses a tiny random checkpoint with the VoxCPM2 layout, so it runs on the CPU in seconds.
"""

from __future__ import annotations

import importlib
import json
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from safetensors.torch import load_file, save_file  # noqa: E402

_PACKAGES = ("transformers", "voxcpm")


def _is_stub(module):
    # Stubs made with types.ModuleType carry no import spec; real modules always do.
    return getattr(module, "__spec__", None) is None


@pytest.fixture(scope="module")
def vx():
    """The real voxcpm/transformers modules; other test modules leave stubs in sys.modules."""
    saved = dict(sys.modules)
    for name, module in saved.items():
        if name != "__main__" and (_is_stub(module) or name.split(".")[0] in _PACKAGES):
            del sys.modules[name]
    try:
        voxcpm2 = importlib.import_module("voxcpm.model.voxcpm2")
        yield types.SimpleNamespace(
            VoxCPM2Model=voxcpm2.VoxCPM2Model,
            VoxCPMConfig=voxcpm2.VoxCPMConfig,
            AudioVAEV2=importlib.import_module("voxcpm.modules.audiovae").AudioVAEV2,
            LlamaTokenizerFast=importlib.import_module("transformers").LlamaTokenizerFast,
        )
    finally:
        sys.modules.clear()
        sys.modules.update(saved)


TINY_CONFIG = {
    "lm_config": {
        "bos_token_id": 1,
        "eos_token_id": 2,
        "hidden_size": 64,
        "intermediate_size": 128,
        "max_position_embeddings": 256,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000,
        "kv_channels": 16,
        "rope_scaling": {
            "type": "longrope",
            "long_factor": [1.0] * 8,
            "short_factor": [1.0] * 8,
            "original_max_position_embeddings": 256,
        },
        "vocab_size": 300,
        "use_mup": False,
        "scale_emb": 12,
        "dim_model_base": 256,
        "scale_depth": 1.4,
    },
    "residual_lm_num_layers": 1,
    "residual_lm_no_rope": True,
    "scalar_quantization_latent_dim": 32,
    "encoder_config": {"hidden_dim": 32, "ffn_dim": 64, "num_heads": 2, "num_layers": 1, "kv_channels": 16},
    "dit_config": {
        "hidden_dim": 32,
        "ffn_dim": 64,
        "num_heads": 2,
        "num_layers": 1,
        "kv_channels": 16,
        "cfm_config": {"sigma_min": 1e-6, "solver": "euler", "t_scheduler": "log-norm", "inference_cfg_rate": 2.0},
    },
    "audio_vae_config": {"encoder_dim": 8, "latent_dim": 64, "decoder_dim": 128},
    "max_length": 64,
    "device": "cpu",
    "dtype": "bfloat16",
}


def _write_tokenizer(vx, path):
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = len(vocab)
    tok = tokenizers.Tokenizer(tokenizers.models.BPE(vocab=vocab, merges=[], unk_token="<unk>", byte_fallback=True))
    vx.LlamaTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>").save_pretrained(
        path
    )


@pytest.fixture(scope="module")
def checkpoint(vx, tmp_path_factory):
    path = tmp_path_factory.mktemp("voxcpm2_tiny")
    (path / "config.json").write_text(json.dumps(TINY_CONFIG))
    _write_tokenizer(vx, path)
    config = vx.VoxCPMConfig.model_validate(TINY_CONFIG)
    torch.manual_seed(0)
    vae = vx.AudioVAEV2(config=config.audio_vae_config)
    model = vx.VoxCPM2Model(config, vx.LlamaTokenizerFast.from_pretrained(path), vae, device="cpu")
    lm = {k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items() if not k.startswith("audio_vae.")}
    save_file(lm, path / "model.safetensors")
    save_file({k: v.contiguous() for k, v in vae.state_dict().items()}, path / "audiovae.safetensors")
    return path


def _assert_matches_checkpoint(model, path):
    expected = load_file(path / "model.safetensors")
    expected.update({f"audio_vae.{k}": v for k, v in load_file(path / "audiovae.safetensors").items()})
    loaded = model.state_dict()
    for key, value in expected.items():
        assert torch.equal(loaded[key].cpu(), value.to(loaded[key].dtype)), key


def test_from_local_loads_checkpoint_in_runtime_dtype(vx, checkpoint):
    model = vx.VoxCPM2Model.from_local(str(checkpoint), optimize=False, device="cpu")

    _assert_matches_checkpoint(model, checkpoint)
    assert model.base_lm.embed_tokens.weight.dtype == torch.bfloat16
    assert next(model.audio_vae.parameters()).dtype == torch.float32
    assert torch.get_default_dtype() == torch.float32


def test_from_local_restores_default_dtype_when_construction_fails(vx, checkpoint, monkeypatch):
    def boom(self, *args, **kwargs):
        assert torch.get_default_dtype() == torch.bfloat16
        raise RuntimeError("boom")

    monkeypatch.setattr(vx.VoxCPM2Model, "__init__", boom)
    with pytest.raises(RuntimeError, match="boom"):
        vx.VoxCPM2Model.from_local(str(checkpoint), optimize=False, device="cpu")
    assert torch.get_default_dtype() == torch.float32


def test_from_local_training_keeps_float32_weights(vx, checkpoint):
    model = vx.VoxCPM2Model.from_local(str(checkpoint), optimize=False, training=True, device="cpu")

    _assert_matches_checkpoint(model, checkpoint)
    assert model.base_lm.embed_tokens.weight.dtype == torch.float32


def test_from_local_pytorch_bin_fallback(vx, checkpoint, tmp_path):
    for f in checkpoint.iterdir():
        if f.name != "model.safetensors":
            (tmp_path / f.name).write_bytes(f.read_bytes())
    torch.save(load_file(checkpoint / "model.safetensors"), tmp_path / "pytorch_model.bin")

    model = vx.VoxCPM2Model.from_local(str(tmp_path), optimize=False, device="cpu")

    _assert_matches_checkpoint(model, checkpoint)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_from_local_builds_on_cuda(vx, checkpoint):
    model = vx.VoxCPM2Model.from_local(str(checkpoint), optimize=False, device="cuda")

    _assert_matches_checkpoint(model, checkpoint)
    assert all(p.is_cuda for p in model.parameters())
    assert all(b.is_cuda for b in model.buffers())
