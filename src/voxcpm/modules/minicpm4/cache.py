from typing import List, Tuple
import torch


class StaticKVCache:
    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        dim_kv_head: int,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        max_length: int = 8192,
    ):
        self.max_length = max_length
        self.num_layers = num_layers

        self.kv_cache = torch.zeros(
            2,
            num_layers,
            batch_size,
            num_kv_heads,
            max_length,
            dim_kv_head,
            device=device,
            dtype=dtype,
        )
        self.current_length = 0

    def get_layer_cache(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.kv_cache[0, layer_idx], self.kv_cache[1, layer_idx]

    def step(self) -> int:
        if self.current_length >= self.max_length:
            raise ValueError("KV cache is full")

        ret = self.current_length
        self.current_length += 1
        return ret

    def fill_caches(self, kv_caches: List[Tuple[torch.Tensor, torch.Tensor]]):
        self.current_length = kv_caches[0][0].size(2)
        self.kv_cache.zero_()
        for i in range(self.num_layers):
            self.kv_cache[0, i, :, :, : self.current_length, :] = kv_caches[i][0]
            self.kv_cache[1, i, :, :, : self.current_length, :] = kv_caches[i][1]

    def fill_caches_with_prefix(
        self,
        prefix_kv_caches: List[Tuple[torch.Tensor, torch.Tensor]],
        suffix_kv_caches: List[Tuple[torch.Tensor, torch.Tensor]],
    ):
        """Populate cache from reusable prefix KV states and per-request suffix KV states.

        Validates layer counts, lengths, shapes, device, and dtype before mutating
        ``self.kv_cache`` or ``self.current_length``.
        """
        if len(prefix_kv_caches) != self.num_layers or len(suffix_kv_caches) != self.num_layers:
            raise ValueError(
                f"Expected {self.num_layers} layers for prefix and suffix KV caches, "
                f"got {len(prefix_kv_caches)} and {len(suffix_kv_caches)}"
            )
        prefix_length = prefix_kv_caches[0][0].size(2)
        suffix_length = suffix_kv_caches[0][0].size(2)
        if prefix_length <= 0 or suffix_length <= 0:
            raise ValueError(
                f"Prefix and suffix KV lengths must be positive, got prefix={prefix_length}, suffix={suffix_length}"
            )
        total_length = prefix_length + suffix_length
        if total_length > self.max_length:
            raise ValueError(
                f"Input sequence needs {total_length} KV-cache positions "
                f"(prefix={prefix_length}, suffix={suffix_length}), but capacity is {self.max_length}."
            )

        expected_b, expected_h, _, expected_d = self.kv_cache.shape[2:]
        expected_prefix = (expected_b, expected_h, prefix_length, expected_d)
        expected_suffix = (expected_b, expected_h, suffix_length, expected_d)
        for i in range(self.num_layers):
            pk, pv = prefix_kv_caches[i]
            sk, sv = suffix_kv_caches[i]
            if pk.shape != expected_prefix or pv.shape != expected_prefix:
                raise ValueError(
                    f"Layer {i} prefix KV shape mismatch: expected {expected_prefix}, "
                    f"got {tuple(pk.shape)} and {tuple(pv.shape)}"
                )
            if sk.shape != expected_suffix or sv.shape != expected_suffix:
                raise ValueError(
                    f"Layer {i} suffix KV shape mismatch: expected {expected_suffix}, "
                    f"got {tuple(sk.shape)} and {tuple(sv.shape)}"
                )
            for tensor in (pk, pv, sk, sv):
                if tensor.device != self.kv_cache.device:
                    raise ValueError(
                        f"Layer {i} KV tensor device {tensor.device} does not match cache device {self.kv_cache.device}"
                    )
                if tensor.dtype != self.kv_cache.dtype:
                    raise ValueError(
                        f"Layer {i} KV tensor dtype {tensor.dtype} does not match cache dtype {self.kv_cache.dtype}"
                    )

        for i in range(self.num_layers):
            self.kv_cache[0, i, :, :, :prefix_length, :] = prefix_kv_caches[i][0]
            self.kv_cache[1, i, :, :, :prefix_length, :] = prefix_kv_caches[i][1]
            self.kv_cache[0, i, :, :, prefix_length:total_length, :] = suffix_kv_caches[i][0]
            self.kv_cache[1, i, :, :, prefix_length:total_length, :] = suffix_kv_caches[i][1]
        if total_length < self.max_length:
            self.kv_cache[:, :, :, :, total_length:, :].zero_()
        self.current_length = total_length
