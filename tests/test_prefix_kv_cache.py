"""Tests for opt-in causal prefix KV caching (OpenBMB/VoxCPM #417).

Loads the real MiniCPM4, StaticKVCache, ScalarQuantizationLayer, VoxCPMLocEnc,
and VoxCPM2Model implementations using tiny synthetic configurations and minimal
stubs for optional heavy dependencies (librosa, transformers, einops, tqdm,
AudioVAE, and diffusion estimator).
"""

from __future__ import annotations

import contextlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SRC_VOXCPM = ROOT / "src" / "voxcpm"


def _minimal_rearrange(tensor: torch.Tensor, pattern: str, **axes) -> torch.Tensor:
    """Minimal pure-PyTorch shim covering the einops patterns used by VoxCPM2."""
    if pattern == "b t p c -> (b t) p c":
        b, t, p, c = tensor.shape
        return tensor.reshape(b * t, p, c)
    if pattern == "(b t) c -> b t c":
        b = axes["b"]
        return tensor.reshape(b, tensor.shape[0] // b, tensor.shape[1])
    if pattern == "b t p d -> b d (t p)":
        b, t, p, d = tensor.shape
        return tensor.permute(0, 3, 1, 2).reshape(b, d, t * p)
    raise NotImplementedError(f"Unsupported rearrange pattern in test shim: {pattern}")


def _load_real_modules():
    """Load real VoxCPM2 core modules in an isolated namespace.

    Returns ``(modules_namespace, restore_fn)`` so lazy relative imports inside
    methods like ``_iter_lora_modules()`` work while the test class runs, and
    ``sys.modules`` is cleanly restored in ``tearDownClass``.
    """
    saved = {}

    def set_mod(name: str, module: types.ModuleType):
        if name not in saved:
            saved[name] = sys.modules.get(name)
        sys.modules[name] = module

    def restore():
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old

    def make_pkg(name: str, path: Path | None = None) -> types.ModuleType:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)] if path is not None else []
        set_mod(name, pkg)
        return pkg

    def load_file(name: str, path: Path) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        set_mod(name, mod)
        spec.loader.exec_module(mod)
        return mod

    def has_optional_package(name: str) -> bool:
        if name in sys.modules:
            return getattr(sys.modules[name], "__spec__", None) is not None
        return importlib.util.find_spec(name) is not None

    try:
        # Optional third-party stubs only when not installed.
        if not has_optional_package("einops"):
            einops_stub = types.ModuleType("einops")
            einops_stub.rearrange = _minimal_rearrange
            set_mod("einops", einops_stub)
        if not has_optional_package("librosa"):
            librosa_stub = types.ModuleType("librosa")
            librosa_stub.load = lambda path, sr=16000, mono=True: (torch.zeros(sr // 10).numpy(), sr)
            librosa_stub.effects = types.SimpleNamespace(trim=lambda y, **kw: (y, (0, len(y))))
            set_mod("librosa", librosa_stub)
        if not has_optional_package("tqdm"):
            tqdm_stub = types.ModuleType("tqdm")
            tqdm_stub.tqdm = lambda it, *a, **kw: it
            set_mod("tqdm", tqdm_stub)
        if not has_optional_package("transformers"):
            tf_stub = types.ModuleType("transformers")
            tf_stub.PreTrainedTokenizer = object
            tf_stub.LlamaTokenizerFast = object
            set_mod("transformers", tf_stub)

        # Build isolated package tree pointing at the real src/voxcpm files.
        pkg_name = "_voxcpm_prefix_test"
        make_pkg(pkg_name, SRC_VOXCPM)
        make_pkg(f"{pkg_name}.modules", SRC_VOXCPM / "modules")
        make_pkg(f"{pkg_name}.modules.minicpm4", SRC_VOXCPM / "modules" / "minicpm4")
        make_pkg(f"{pkg_name}.modules.layers", SRC_VOXCPM / "modules" / "layers")
        make_pkg(f"{pkg_name}.modules.locenc", SRC_VOXCPM / "modules" / "locenc")
        make_pkg(f"{pkg_name}.modules.audiovae", SRC_VOXCPM / "modules" / "audiovae")
        make_pkg(f"{pkg_name}.modules.locdit", SRC_VOXCPM / "modules" / "locdit")
        make_pkg(f"{pkg_name}.model", SRC_VOXCPM / "model")

        cpm_cfg = load_file(f"{pkg_name}.modules.minicpm4.config", SRC_VOXCPM / "modules" / "minicpm4" / "config.py")
        cpm_cache = load_file(f"{pkg_name}.modules.minicpm4.cache", SRC_VOXCPM / "modules" / "minicpm4" / "cache.py")
        cpm_model = load_file(f"{pkg_name}.modules.minicpm4.model", SRC_VOXCPM / "modules" / "minicpm4" / "model.py")
        minicpm_pkg = sys.modules[f"{pkg_name}.modules.minicpm4"]
        minicpm_pkg.MiniCPM4Config = cpm_cfg.MiniCPM4Config
        minicpm_pkg.MiniCPMModel = cpm_model.MiniCPMModel

        sq = load_file(
            f"{pkg_name}.modules.layers.scalar_quantization_layer",
            SRC_VOXCPM / "modules" / "layers" / "scalar_quantization_layer.py",
        )
        lora = load_file(f"{pkg_name}.modules.layers.lora", SRC_VOXCPM / "modules" / "layers" / "lora.py")
        layers_pkg = sys.modules[f"{pkg_name}.modules.layers"]
        layers_pkg.ScalarQuantizationLayer = sq.ScalarQuantizationLayer
        layers_pkg.lora = lora

        locenc = load_file(
            f"{pkg_name}.modules.locenc.local_encoder",
            SRC_VOXCPM / "modules" / "locenc" / "local_encoder.py",
        )
        locenc_pkg = sys.modules[f"{pkg_name}.modules.locenc"]
        locenc_pkg.VoxCPMLocEnc = locenc.VoxCPMLocEnc

        # Lightweight stubs for AudioVAEV2 and UnifiedCFM/VoxCPMLocDiTV2 so we
        # don't allocate large convolutional/diffusion weights.
        from pydantic import BaseModel

        class _DummyVAEConfig(BaseModel):
            pass

        class _DummyAudioVAEV2(nn.Module):
            def __init__(self, latent_dim: int = 8, chunk_size: int = 4, sample_rate: int = 16000):
                super().__init__()
                self.latent_dim = latent_dim
                self.chunk_size = chunk_size
                self.decode_chunk_size = chunk_size
                self.sample_rate = sample_rate
                self.out_sample_rate = sample_rate

            def encode(self, audio: torch.Tensor, sr: int) -> torch.Tensor:
                # Deterministic synthetic encoding based on input bytes.
                gen = torch.Generator(device="cpu").manual_seed(int(audio.abs().sum().item() * 1000) + audio.size(1))
                patches = max(2, audio.size(1) // (self.chunk_size * 2))
                return torch.randn(1, self.latent_dim, patches * 2, generator=gen)

            def decode(self, z: torch.Tensor) -> torch.Tensor:
                b, _, t = z.shape
                return z.mean(dim=1, keepdim=True).repeat_interleave(self.chunk_size, dim=-1).reshape(b, 1, t * self.chunk_size)

            @contextlib.contextmanager
            def streaming_decode(self):
                vae = self

                class _Dec:
                    def decode_chunk(self, z: torch.Tensor) -> torch.Tensor:
                        return vae.decode(z)

                yield _Dec()

        class _DummyCfmConfig(BaseModel):
            inference_cfg_rate: float = 1.0

        class _DummyDiT(nn.Module):
            def __init__(self, config, in_channels: int):
                super().__init__()
                self.proj = nn.Linear(config.hidden_size, in_channels)

        class _DummyCFM(nn.Module):
            def __init__(self, in_channels: int, cfm_params, estimator, mean_mode: bool = False):
                super().__init__()
                self.in_channels = in_channels
                self.estimator = estimator
                self.mean_mode = mean_mode

            def forward(self, mu, patch_size, cond, n_timesteps=10, cfg_value=1.0):
                noise = torch.randn((mu.size(0), self.in_channels, patch_size), device=mu.device, dtype=mu.dtype)
                base = torch.tanh(self.estimator.proj(mu[:, : self.estimator.proj.in_features])).unsqueeze(-1)
                return 0.5 * cond + 0.3 * base + 0.2 * noise

        audiovae_pkg = sys.modules[f"{pkg_name}.modules.audiovae"]
        audiovae_pkg.AudioVAEV2 = _DummyAudioVAEV2
        audiovae_pkg.AudioVAEConfigV2 = _DummyVAEConfig

        locdit_pkg = sys.modules[f"{pkg_name}.modules.locdit"]
        locdit_pkg.CfmConfig = _DummyCfmConfig
        locdit_pkg.UnifiedCFM = _DummyCFM
        locdit_pkg.VoxCPMLocDiTV2 = _DummyDiT

        utils = load_file(f"{pkg_name}.model.utils", SRC_VOXCPM / "model" / "utils.py")
        voxcpm2 = load_file(f"{pkg_name}.model.voxcpm2", SRC_VOXCPM / "model" / "voxcpm2.py")

        return (
            types.SimpleNamespace(
                cpm_cfg=cpm_cfg,
                cpm_cache=cpm_cache,
                cpm_model=cpm_model,
                utils=utils,
                voxcpm2=voxcpm2,
                DummyAudioVAEV2=_DummyAudioVAEV2,
                DummyCfmConfig=_DummyCfmConfig,
            ),
            restore,
        )
    except Exception:
        restore()
        raise


class _TinyTokenizer:
    def __init__(self):
        self.vocab = {chr(ord("a") + i): i + 1 for i in range(26)}
        self.vocab[" "] = 27

    def tokenize(self, text: str):
        return [ch for ch in text.lower() if ch in self.vocab] or ["a"]

    def convert_tokens_to_ids(self, tokens):
        return [self.vocab.get(t, 1) for t in tokens]


def _make_lm_config(mods, *, max_pos=64, orig_max_pos=32, use_mup=True, no_rope=False, num_layers=2, long_factor=1.25):
    hidden_size = 32
    num_heads = 4
    head_dim = hidden_size // num_heads
    return mods.cpm_cfg.MiniCPM4Config(
        bos_token_id=0,
        eos_token_id=1,
        hidden_size=hidden_size,
        intermediate_size=64,
        max_position_embeddings=max_pos,
        num_attention_heads=num_heads,
        num_hidden_layers=num_layers,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_scaling=mods.cpm_cfg.RopeScalingConfig(
            type="longrope",
            long_factor=[long_factor] * (head_dim // 2),
            short_factor=[1.0] * (head_dim // 2),
            original_max_position_embeddings=orig_max_pos,
        ),
        vocab_size=128,
        use_mup=use_mup,
        scale_emb=2.0 if use_mup else 1.0,
        dim_model_base=hidden_size,
        scale_depth=1.0,
        rope_theta=10000.0,
        no_rope=no_rope,
    )


def _make_voxcpm2(mods, *, seed=123, max_length=64, residual_lm_no_rope=False, use_mup=True, lora_config=None):
    torch.manual_seed(seed)
    lm_cfg = _make_lm_config(mods, max_pos=max_length, orig_max_pos=max_length // 2, use_mup=use_mup)
    cfg = mods.voxcpm2.VoxCPMConfig(
        lm_config=lm_cfg,
        patch_size=2,
        feat_dim=8,
        residual_lm_num_layers=2,
        residual_lm_no_rope=residual_lm_no_rope,
        scalar_quantization_latent_dim=16,
        scalar_quantization_scale=9,
        encoder_config=mods.voxcpm2.VoxCPMEncoderConfig(
            hidden_dim=16, ffn_dim=32, num_heads=2, num_layers=1
        ),
        dit_config=mods.voxcpm2.VoxCPMDitConfig(
            hidden_dim=16, ffn_dim=32, num_heads=2, num_layers=1, cfm_config=mods.DummyCfmConfig()
        ),
        max_length=max_length,
        device="cpu",
        dtype="float32",
    )
    vae = mods.DummyAudioVAEV2(latent_dim=8, chunk_size=4, sample_rate=16000)
    model = mods.voxcpm2.VoxCPM2Model(cfg, _TinyTokenizer(), vae, lora_config=lora_config, device="cpu").eval()
    return model


def _synthetic_prompt_cache(model, *, ref_len=None, prompt_text=None, prompt_len=None, cache_lm_prefix=False, seed=7):
    """Build a synthetic prompt cache without reading any audio file."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cache = {}
    if ref_len is not None:
        cache["ref_audio_feat"] = torch.randn(ref_len, model.patch_size, model.audio_vae.latent_dim, generator=gen)
    if prompt_text is not None and prompt_len is not None:
        cache["prompt_text"] = prompt_text
        cache["audio_feat"] = torch.randn(prompt_len, model.patch_size, model.audio_vae.latent_dim, generator=gen)
    has_ref = "ref_audio_feat" in cache
    has_prompt = "audio_feat" in cache
    if has_ref and has_prompt:
        cache["mode"] = "ref_continuation"
    elif has_ref:
        cache["mode"] = "reference"
    else:
        cache["mode"] = "continuation"
    if cache_lm_prefix and has_ref:
        with torch.inference_mode():
            cache["lm_prefix_cache"] = model._build_ref_lm_prefix_cache(cache["ref_audio_feat"])
    return cache


class _PrefillSpy:
    """Records sequence lengths passed to base_lm.forward and residual_lm.forward."""

    def __init__(self, model):
        self.base_lens = []
        self.res_lens = []
        self.enc_lens = []
        self._orig_base = model.base_lm.forward
        self._orig_res = model.residual_lm.forward
        self._orig_enc = model.feat_encoder.forward
        self._model = model

    def __enter__(self):
        def base_wrap(inputs_embeds, is_causal=True, past_key_values=None):
            self.base_lens.append((inputs_embeds.size(1), 0 if past_key_values is None else past_key_values[0][0].size(2)))
            return self._orig_base(inputs_embeds=inputs_embeds, is_causal=is_causal, past_key_values=past_key_values)

        def res_wrap(inputs_embeds, is_causal=True, past_key_values=None):
            self.res_lens.append((inputs_embeds.size(1), 0 if past_key_values is None else past_key_values[0][0].size(2)))
            return self._orig_res(inputs_embeds=inputs_embeds, is_causal=is_causal, past_key_values=past_key_values)

        def enc_wrap(x):
            self.enc_lens.append(x.size(1))
            return self._orig_enc(x)

        self._model.base_lm.forward = base_wrap
        self._model.residual_lm.forward = res_wrap
        self._model.feat_encoder.forward = enc_wrap
        return self

    def __exit__(self, *args):
        self._model.base_lm.forward = self._orig_base
        self._model.residual_lm.forward = self._orig_res
        self._model.feat_encoder.forward = self._orig_enc


class TestMiniCPMPrefixKVCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mods, cls._restore_mods = _load_real_modules()

    @classmethod
    def tearDownClass(cls):
        cls._restore_mods()

    def test_offset_prefill_and_decode_match_full_forward(self):
        # Exercises LongRoPE with long_factor != short_factor, both use_mup settings,
        # and both RoPE / no_rope modes.
        for use_mup in (True, False):
            for no_rope in (False, True):
                with self.subTest(use_mup=use_mup, no_rope=no_rope):
                    torch.manual_seed(11)
                    cfg = _make_lm_config(self.mods, max_pos=64, orig_max_pos=16, use_mup=use_mup, no_rope=no_rope)
                    model = self.mods.cpm_model.MiniCPMModel(cfg).eval()
                    inputs = torch.randn(1, 24, 32)
                    prefix_len = 18  # past original_max_position_embeddings=16

                    with torch.inference_mode():
                        full_hidden, full_kv = model(inputs, is_causal=True)
                        _, prefix_kv = model(inputs[:, :prefix_len], is_causal=True)
                        prefix_snapshot = [(k.clone(), v.clone()) for k, v in prefix_kv]

                        suffix_hidden, suffix_kv = model(
                            inputs[:, prefix_len:], is_causal=True, past_key_values=prefix_kv
                        )
                        torch.testing.assert_close(suffix_hidden, full_hidden[:, prefix_len:], rtol=1e-5, atol=1e-6)
                        for i in range(len(full_kv)):
                            cat_k = torch.cat((prefix_kv[i][0], suffix_kv[i][0]), dim=2)
                            cat_v = torch.cat((prefix_kv[i][1], suffix_kv[i][1]), dim=2)
                            torch.testing.assert_close(cat_k, full_kv[i][0], rtol=1e-5, atol=1e-6)
                            torch.testing.assert_close(cat_v, full_kv[i][1], rtol=1e-5, atol=1e-6)

                        model.setup_cache(1, 40, "cpu", torch.float32)
                        # Poison cache first to verify tail zeroing / masking.
                        model.kv_cache.kv_cache.fill_(999.0)
                        model.kv_cache.fill_caches_with_prefix(prefix_kv, suffix_kv)
                        self.assertEqual(model.kv_cache.current_length, inputs.size(1))
                        self.assertTrue((model.kv_cache.kv_cache[:, :, :, :, inputs.size(1) :, :] == 0).all())

                        step_token = torch.randn(1, 32)
                        step_out = model.forward_step(step_token, torch.tensor([model.kv_cache.step()]))
                        ref_out, _ = model(torch.cat((inputs, step_token.unsqueeze(1)), dim=1), is_causal=True)
                        torch.testing.assert_close(step_out, ref_out[:, -1], rtol=1e-5, atol=1e-6)

                        # Cached prefix tensors must remain untouched after decode writes.
                        for (ok, ov), (nk, nv) in zip(prefix_snapshot, prefix_kv):
                            torch.testing.assert_close(ok, nk, rtol=0, atol=0)
                            torch.testing.assert_close(ov, nv, rtol=0, atol=0)

    def test_offset_prefill_bfloat16(self):
        torch.manual_seed(29)
        cfg = _make_lm_config(self.mods, max_pos=48, orig_max_pos=24)
        model = self.mods.cpm_model.MiniCPMModel(cfg).to(torch.bfloat16).eval()
        inputs = torch.randn(1, 16, 32, dtype=torch.bfloat16)
        with torch.inference_mode():
            full_hidden, _ = model(inputs, is_causal=True)
            _, prefix_kv = model(inputs[:, :10], is_causal=True)
            suffix_hidden, suffix_kv = model(inputs[:, 10:], is_causal=True, past_key_values=prefix_kv)
        torch.testing.assert_close(suffix_hidden, full_hidden[:, 10:], rtol=2e-2, atol=2e-2)
        self.assertEqual(suffix_kv[0][0].dtype, torch.bfloat16)

    def test_static_kv_cache_prefix_validation_preserves_state(self):
        cache = self.mods.cpm_cache.StaticKVCache(2, 2, 4, 1, "cpu", torch.float32, max_length=6)
        p = [(torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4)) for _ in range(2)]
        s = [(torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4)) for _ in range(2)]
        cache.fill_caches_with_prefix(p, s)
        saved_buf = cache.kv_cache.clone()
        self.assertEqual(cache.current_length, 4)

        # Overflow
        s_big = [(torch.randn(1, 2, 5, 4), torch.randn(1, 2, 5, 4)) for _ in range(2)]
        with self.assertRaisesRegex(ValueError, "capacity"):
            cache.fill_caches_with_prefix(p, s_big)
        # Wrong layer count
        with self.assertRaisesRegex(ValueError, "Expected 2 layers"):
            cache.fill_caches_with_prefix(p[:1], s)
        # Wrong dtype
        s_f16 = [(k.to(torch.float16), v.to(torch.float16)) for k, v in s]
        with self.assertRaisesRegex(ValueError, "dtype"):
            cache.fill_caches_with_prefix(p, s_f16)
        # Zero length
        s_empty = [(torch.empty(1, 2, 0, 4), torch.empty(1, 2, 0, 4)) for _ in range(2)]
        with self.assertRaisesRegex(ValueError, "positive"):
            cache.fill_caches_with_prefix(p, s_empty)
        # Wrong shape
        s_bad_shape = [(torch.randn(1, 1, 2, 4), torch.randn(1, 1, 2, 4)) for _ in range(2)]
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            cache.fill_caches_with_prefix(p, s_bad_shape)

        self.assertEqual(cache.current_length, 4)
        torch.testing.assert_close(cache.kv_cache, saved_buf, rtol=0, atol=0)

    def test_model_forward_rejects_invalid_past_key_values(self):
        cfg = _make_lm_config(self.mods, max_pos=16, orig_max_pos=16)
        model = self.mods.cpm_model.MiniCPMModel(cfg).eval()
        inputs = torch.randn(1, 6, 32)
        with torch.inference_mode():
            _, prefix_kv = model(inputs[:, :4], is_causal=True)
            with self.assertRaisesRegex(ValueError, "is_causal=True"):
                model(inputs[:, 4:], is_causal=False, past_key_values=prefix_kv)
            with self.assertRaisesRegex(ValueError, "at least one token"):
                model(inputs[:, :0], is_causal=True, past_key_values=prefix_kv)
            with self.assertRaisesRegex(ValueError, "layers"):
                model(inputs[:, 4:], is_causal=True, past_key_values=prefix_kv[:1])
            with self.assertRaisesRegex(ValueError, "max_position_embeddings"):
                model(torch.randn(1, 13, 32), is_causal=True, past_key_values=prefix_kv)
            bad_dtype = [(k.to(torch.float16), v.to(torch.float16)) for k, v in prefix_kv]
            with self.assertRaisesRegex(ValueError, "dtype"):
                model(inputs[:, 4:], is_causal=True, past_key_values=bad_dtype)


class TestVoxCPM2RefPrefixCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mods, cls._restore_mods = _load_real_modules()

    @classmethod
    def tearDownClass(cls):
        cls._restore_mods()

    def _run_gen(self, model, target_text, cache, *, streaming=False, seed=42, max_len=5, min_len=2):
        if streaming:
            chunks = list(
                model.generate_with_prompt_cache_streaming(
                    target_text=target_text,
                    prompt_cache=cache,
                    min_len=min_len,
                    max_len=max_len,
                    inference_timesteps=2,
                    cfg_value=1.0,
                    retry_badcase=False,
                    seed=seed,
                )
            )
            return chunks
        return model.generate_with_prompt_cache(
            target_text=target_text,
            prompt_cache=cache,
            min_len=min_len,
            max_len=max_len,
            inference_timesteps=2,
            cfg_value=1.0,
            retry_badcase=False,
            seed=seed,
        )

    def test_reference_and_ref_continuation_match_non_streaming_and_streaming(self):
        for mode in ("reference", "ref_continuation"):
            for no_rope in (False, True):
                for streaming in (False, True):
                    with self.subTest(mode=mode, no_rope=no_rope, streaming=streaming):
                        model = _make_voxcpm2(self.mods, seed=101, max_length=64, residual_lm_no_rope=no_rope)
                        kwargs = dict(ref_len=6, seed=19)
                        if mode == "ref_continuation":
                            kwargs.update(prompt_text="hi ", prompt_len=3)
                        uncached = _synthetic_prompt_cache(model, cache_lm_prefix=False, **kwargs)
                        cached = _synthetic_prompt_cache(model, cache_lm_prefix=True, **kwargs)
                        self.assertNotIn("lm_prefix_cache", uncached)
                        self.assertIn("lm_prefix_cache", cached)

                        expected = self._run_gen(model, "hello world", uncached, streaming=streaming, seed=77, max_len=4)
                        prefix_snapshot = [
                            (k.clone(), v.clone()) for k, v in cached["lm_prefix_cache"]["base_kv"]
                        ]
                        with _PrefillSpy(model) as spy:
                            actual = self._run_gen(model, "hello world", cached, streaming=streaming, seed=77, max_len=4)

                        # Confirm prefill actually skipped the 8-row [ref_start, 6 ref, ref_end] prefix.
                        self.assertEqual(len(spy.base_lens), 1)
                        self.assertEqual(spy.base_lens[0][1], 8)
                        self.assertEqual(spy.res_lens[0][1], 8)
                        # feat_encoder saw suffix length on prefill (first call), not full prefix+suffix.
                        self.assertEqual(spy.enc_lens[0], spy.base_lens[0][0])

                        if streaming:
                            self.assertEqual(len(actual), len(expected))
                            for (a_wav, a_tok, a_feat), (e_wav, e_tok, e_feat) in zip(actual, expected):
                                torch.testing.assert_close(a_wav, e_wav, rtol=1e-5, atol=1e-5)
                                torch.testing.assert_close(a_tok, e_tok)
                                self.assertEqual(len(a_feat), len(e_feat))
                                for af, ef in zip(a_feat, e_feat):
                                    torch.testing.assert_close(af, ef, rtol=1e-5, atol=1e-5)
                        else:
                            a_wav, a_tok, a_feat = actual
                            e_wav, e_tok, e_feat = expected
                            torch.testing.assert_close(a_wav, e_wav, rtol=1e-5, atol=1e-5)
                            torch.testing.assert_close(a_tok, e_tok)
                            torch.testing.assert_close(a_feat, e_feat, rtol=1e-5, atol=1e-5)

                        # Stored prefix KV must be unchanged after generation.
                        for (ok, ov), (nk, nv) in zip(prefix_snapshot, cached["lm_prefix_cache"]["base_kv"]):
                            torch.testing.assert_close(ok, nk, rtol=0, atol=0)
                            torch.testing.assert_close(ov, nv, rtol=0, atol=0)

    def test_consecutive_changed_target_text_and_changed_reference_independence(self):
        model = _make_voxcpm2(self.mods, seed=202, max_length=64)
        ref_a_uncached = _synthetic_prompt_cache(model, ref_len=10, seed=1, cache_lm_prefix=False)
        ref_a_cached = _synthetic_prompt_cache(model, ref_len=10, seed=1, cache_lm_prefix=True)
        ref_b_uncached = _synthetic_prompt_cache(model, ref_len=4, seed=2, cache_lm_prefix=False)
        ref_b_cached = _synthetic_prompt_cache(model, ref_len=4, seed=2, cache_lm_prefix=True)

        sequence = [
            ("first sentence", ref_a_uncached, ref_a_cached, 12, 11),
            ("different text", ref_a_uncached, ref_a_cached, 12, 22),
            ("short", ref_b_uncached, ref_b_cached, 6, 33),
            ("back to speaker a", ref_a_uncached, ref_a_cached, 12, 44),
        ]
        for text, uncached, cached, expected_prefix_len, seed in sequence:
            e_wav, e_tok, e_feat = self._run_gen(model, text, uncached, seed=seed, max_len=3)
            with _PrefillSpy(model) as spy:
                a_wav, a_tok, a_feat = self._run_gen(model, text, cached, seed=seed, max_len=3)
            self.assertEqual(spy.base_lens[0][1], expected_prefix_len)
            torch.testing.assert_close(a_wav, e_wav, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(a_tok, e_tok)
            torch.testing.assert_close(a_feat, e_feat, rtol=1e-5, atol=1e-5)

    def test_continuation_only_mode_does_not_cache_lm_prefix(self):
        model = _make_voxcpm2(self.mods, seed=303, max_length=64)
        # Call real build_prompt_cache with patched _encode_wav to verify opt-in gating.
        fake_feat = torch.randn(5, model.patch_size, model.audio_vae.latent_dim)
        model._encode_wav = lambda path, padding_mode="right", trim_silence_vad=False: fake_feat
        cache = model.build_prompt_cache(
            prompt_text="hello ", prompt_wav_path="synthetic.wav", cache_lm_prefix=True
        )
        self.assertEqual(cache["mode"], "continuation")
        self.assertNotIn("lm_prefix_cache", cache)
        with _PrefillSpy(model) as spy:
            self._run_gen(model, "world", cache, seed=5, max_len=3)
        self.assertEqual(spy.base_lens[0][1], 0)

    def test_build_prompt_cache_default_is_opt_in_false(self):
        model = _make_voxcpm2(self.mods, seed=304, max_length=64)
        fake_feat = torch.randn(5, model.patch_size, model.audio_vae.latent_dim)
        model._encode_wav = lambda path, padding_mode="right", trim_silence_vad=False: fake_feat
        default_cache = model.build_prompt_cache(reference_wav_path="synthetic.wav")
        self.assertNotIn("lm_prefix_cache", default_cache)
        opt_in_cache = model.build_prompt_cache(reference_wav_path="synthetic.wav", cache_lm_prefix=True)
        self.assertIn("lm_prefix_cache", opt_in_cache)

        model.train()
        training_cache = model.build_prompt_cache(reference_wav_path="synthetic.wav", cache_lm_prefix=True)
        self.assertNotIn("lm_prefix_cache", training_cache)
        self.assertIsNone(model._get_valid_ref_lm_prefix_cache(opt_in_cache))

    def test_merge_prompt_cache_composes_with_ref_prefix_cache(self):
        model = _make_voxcpm2(self.mods, seed=404, max_length=64)
        base_uncached = _synthetic_prompt_cache(model, ref_len=5, seed=9, cache_lm_prefix=False)
        base_cached = _synthetic_prompt_cache(model, ref_len=5, seed=9, cache_lm_prefix=True)
        new_feat = torch.randn(2, model.patch_size, model.audio_vae.latent_dim)

        merged_uncached = model.merge_prompt_cache(base_uncached, "abc ", new_feat)
        merged_cached = model.merge_prompt_cache(base_cached, "abc ", new_feat)
        self.assertIn("lm_prefix_cache", merged_cached)

        e_wav, e_tok, e_feat = self._run_gen(model, "xyz", merged_uncached, seed=15, max_len=3)
        with _PrefillSpy(model) as spy:
            a_wav, a_tok, a_feat = self._run_gen(model, "xyz", merged_cached, seed=15, max_len=3)
        self.assertEqual(spy.base_lens[0][1], 7)
        torch.testing.assert_close(a_wav, e_wav, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(a_tok, e_tok)
        torch.testing.assert_close(a_feat, e_feat, rtol=1e-5, atol=1e-5)

    def test_stale_and_invalid_caches_fall_back_without_leaking(self):
        model = _make_voxcpm2(self.mods, seed=505, max_length=64)
        other_model = _make_voxcpm2(self.mods, seed=606, max_length=64)

        # 1. In-place mutation of ref_audio_feat invalidates cache.
        mutated = _synthetic_prompt_cache(model, ref_len=5, seed=3, cache_lm_prefix=True)
        mutated["ref_audio_feat"].add_(1.5)
        fresh = {k: v for k, v in mutated.items() if k != "lm_prefix_cache"}
        e_wav, _, e_feat = self._run_gen(model, "test", fresh, seed=21, max_len=3)
        with _PrefillSpy(model) as spy:
            a_wav, _, a_feat = self._run_gen(model, "test", mutated, seed=21, max_len=3)
        self.assertEqual(spy.base_lens[0][1], 0)
        torch.testing.assert_close(a_wav, e_wav, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(a_feat, e_feat, rtol=1e-5, atol=1e-5)

        # 2. Model invalidation hook / LoRA lifecycle methods invalidate cache.
        for invalidate_fn in (model.invalidate_prefix_cache, lambda: model.set_lora_enabled(False), model.reset_lora_weights):
            c = _synthetic_prompt_cache(model, ref_len=5, seed=4, cache_lm_prefix=True)
            invalidate_fn()
            with _PrefillSpy(model) as spy:
                self._run_gen(model, "test", c, seed=21, max_len=3)
            self.assertEqual(spy.base_lens[0][1], 0)

        # 3. Cross-model cache reuse is rejected and recomputed for other_model.
        foreign = _synthetic_prompt_cache(model, ref_len=5, seed=5, cache_lm_prefix=True)
        foreign_plain = {k: v for k, v in foreign.items() if k != "lm_prefix_cache"}
        e_wav, _, e_feat = self._run_gen(other_model, "test", foreign_plain, seed=21, max_len=3)
        with _PrefillSpy(other_model) as spy:
            a_wav, _, a_feat = self._run_gen(other_model, "test", foreign, seed=21, max_len=3)
        self.assertEqual(spy.base_lens[0][1], 0)
        torch.testing.assert_close(a_wav, e_wav, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(a_feat, e_feat, rtol=1e-5, atol=1e-5)

        # 4. Corrupted KV shapes / layer count / kind fall back cleanly.
        corrupt_cases = [
            lambda c: c["lm_prefix_cache"].update(kind="bad_kind"),
            lambda c: c["lm_prefix_cache"].update(base_kv=c["lm_prefix_cache"]["base_kv"][:1]),
            lambda c: c["lm_prefix_cache"].update(
                base_kv=[(torch.zeros(1, 2, 3, 8), torch.zeros(1, 2, 3, 8))] * len(model.base_lm.layers)
            ),
            lambda c: c["lm_prefix_cache"].update(
                residual_kv=[(k.to(torch.float16), v.to(torch.float16)) for k, v in c["lm_prefix_cache"]["residual_kv"]]
            ),
        ]
        for mutate in corrupt_cases:
            c = _synthetic_prompt_cache(model, ref_len=5, seed=6, cache_lm_prefix=True)
            plain = {k: v for k, v in c.items() if k != "lm_prefix_cache"}
            mutate(c)
            e_wav, _, _ = self._run_gen(model, "test", plain, seed=21, max_len=3)
            with _PrefillSpy(model) as spy:
                a_wav, _, _ = self._run_gen(model, "test", c, seed=21, max_len=3)
            self.assertEqual(spy.base_lens[0][1], 0)
            torch.testing.assert_close(a_wav, e_wav, rtol=1e-5, atol=1e-5)

    def test_capacity_overflow_raises_without_corrupting_existing_cache(self):
        model = _make_voxcpm2(self.mods, seed=707, max_length=16)
        valid_cache = _synthetic_prompt_cache(model, ref_len=6, seed=8, cache_lm_prefix=True)
        # First run fills cache validly (8 prefix + 5 suffix = 13 <= 16).
        self._run_gen(model, "abcd", valid_cache, seed=1, max_len=2)
        saved_base_len = model.base_lm.kv_cache.current_length
        saved_base_kv = model.base_lm.kv_cache.kv_cache.clone()
        saved_res_len = model.residual_lm.kv_cache.current_length
        saved_res_kv = model.residual_lm.kv_cache.kv_cache.clone()

        # Oversized target text (8 prefix + 11 suffix = 19 > 16) must raise without mutating cache.
        with self.assertRaisesRegex(ValueError, "capacity"):
            self._run_gen(model, "abcdefghij", valid_cache, seed=1, max_len=2)
        self.assertEqual(model.base_lm.kv_cache.current_length, saved_base_len)
        self.assertEqual(model.residual_lm.kv_cache.current_length, saved_res_len)
        torch.testing.assert_close(model.base_lm.kv_cache.kv_cache, saved_base_kv, rtol=0, atol=0)
        torch.testing.assert_close(model.residual_lm.kv_cache.kv_cache, saved_res_kv, rtol=0, atol=0)

        # Building a prefix cache that leaves zero room for target tokens must raise.
        with self.assertRaisesRegex(ValueError, "exceeds or fills KV cache capacity"):
            _synthetic_prompt_cache(model, ref_len=14, seed=9, cache_lm_prefix=True)

    def test_retry_badcase_reuses_uncorrupted_prefix_cache(self):
        model = _make_voxcpm2(self.mods, seed=808, max_length=64)
        uncached = _synthetic_prompt_cache(model, ref_len=5, seed=10, cache_lm_prefix=False)
        cached = _synthetic_prompt_cache(model, ref_len=5, seed=10, cache_lm_prefix=True)

        # Ratio threshold tiny so attempt 1 triggers retry, attempt 2 hits retry_badcase_max_times=2.
        expected = model.generate_with_prompt_cache(
            target_text="a",
            prompt_cache=uncached,
            min_len=2,
            max_len=4,
            inference_timesteps=2,
            cfg_value=1.0,
            retry_badcase=True,
            retry_badcase_max_times=2,
            retry_badcase_ratio_threshold=0.1,
            seed=99,
        )
        with _PrefillSpy(model) as spy:
            actual = model.generate_with_prompt_cache(
                target_text="a",
                prompt_cache=cached,
                min_len=2,
                max_len=4,
                inference_timesteps=2,
                cfg_value=1.0,
                retry_badcase=True,
                retry_badcase_max_times=2,
                retry_badcase_ratio_threshold=0.1,
                seed=99,
            )
        self.assertEqual(len(spy.base_lens), 2)
        self.assertEqual(spy.base_lens[0][1], 7)
        self.assertEqual(spy.base_lens[1][1], 7)
        torch.testing.assert_close(actual[0], expected[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(actual[2], expected[2], rtol=1e-5, atol=1e-5)

    def test_lora_toggle_and_reset_invalidate_and_match_output(self):
        lora_cfg = self.mods.voxcpm2.LoRAConfig(enable_lm=True, enable_dit=False, enable_proj=False, r=2, alpha=4)
        model = _make_voxcpm2(self.mods, seed=909, max_length=64, lora_config=lora_cfg)
        # Give lora_B non-zero weights so enabling vs disabling LoRA changes outputs.
        with torch.no_grad():
            for module in model._iter_lora_modules():
                module.lora_B.fill_(0.25)

        cached = _synthetic_prompt_cache(model, ref_len=5, seed=12, cache_lm_prefix=True)
        plain = {k: v for k, v in cached.items() if k != "lm_prefix_cache"}

        # Cache hit while LoRA stays enabled.
        e_on, _, _ = self._run_gen(model, "hi there", plain, seed=31, max_len=3)
        with _PrefillSpy(model) as spy_hit:
            a_on, _, _ = self._run_gen(model, "hi there", cached, seed=31, max_len=3)
        self.assertEqual(spy_hit.base_lens[0][1], 7)
        torch.testing.assert_close(a_on, e_on, rtol=1e-5, atol=1e-5)

        # Disabling LoRA invalidates cache and produces the LoRA-disabled output (not stale LoRA-enabled KV).
        model.set_lora_enabled(False)
        e_off, _, _ = self._run_gen(model, "hi there", plain, seed=31, max_len=3)
        self.assertFalse(torch.allclose(e_on, e_off))
        with _PrefillSpy(model) as spy_miss:
            a_off, _, _ = self._run_gen(model, "hi there", cached, seed=31, max_len=3)
        self.assertEqual(spy_miss.base_lens[0][1], 0)
        torch.testing.assert_close(a_off, e_off, rtol=1e-5, atol=1e-5)

        # Re-enabling LoRA also keeps version monotonic so old cache remains invalidated.
        model.set_lora_enabled(True)
        with _PrefillSpy(model) as spy_miss2:
            a_on2, _, _ = self._run_gen(model, "hi there", cached, seed=31, max_len=3)
        self.assertEqual(spy_miss2.base_lens[0][1], 0)
        torch.testing.assert_close(a_on2, e_on, rtol=1e-5, atol=1e-5)

        # Resetting LoRA invalidates a freshly built cache too.
        cached2 = _synthetic_prompt_cache(model, ref_len=5, seed=12, cache_lm_prefix=True)
        model.reset_lora_weights()
        e_reset, _, _ = self._run_gen(model, "hi there", plain, seed=31, max_len=3)
        with _PrefillSpy(model) as spy_reset:
            a_reset, _, _ = self._run_gen(model, "hi there", cached2, seed=31, max_len=3)
        self.assertEqual(spy_reset.base_lens[0][1], 0)
        torch.testing.assert_close(a_reset, e_reset, rtol=1e-5, atol=1e-5)

    def test_mode_change_ignores_stale_lm_prefix_cache(self):
        model = _make_voxcpm2(self.mods, seed=910, max_length=64)
        c = _synthetic_prompt_cache(model, ref_len=5, seed=14, cache_lm_prefix=True)
        # Mutate dict into continuation mode while leaving stale lm_prefix_cache behind.
        c["mode"] = "continuation"
        c["prompt_text"] = "hey "
        c["audio_feat"] = torch.randn(3, model.patch_size, model.audio_vae.latent_dim)
        plain = {k: v for k, v in c.items() if k != "lm_prefix_cache"}
        e_wav, _, _ = self._run_gen(model, "there", plain, seed=55, max_len=3)
        with _PrefillSpy(model) as spy:
            a_wav, _, _ = self._run_gen(model, "there", c, seed=55, max_len=3)
        self.assertEqual(spy.base_lens[0][1], 0)
        torch.testing.assert_close(a_wav, e_wav, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
