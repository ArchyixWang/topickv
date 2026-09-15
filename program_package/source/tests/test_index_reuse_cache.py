from __future__ import annotations

import unittest

import torch

from kv_offload.indexer import HierarchicalIndex


class IndexReuseCacheTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20260714)
        self.keys = torch.randn(2, 32, 8, dtype=torch.float16)
        self.token_indices = torch.arange(32, dtype=torch.long)
        self.index = HierarchicalIndex(
            num_layers=1,
            num_kv_heads=2,
            num_norm_buckets=4,
            M=4,
            ef_construction=20,
            ef_search=8,
            random_seed=20260713,
            num_threads=1,
            build_workers=1,
        )

    def test_identical_layer_reuses_cached_indices(self) -> None:
        cold = self.index.build_layer_indices(
            0, self.keys, self.token_indices, reuse=True
        )
        cold_indices = self.index.indices[0][0]
        self.index.clear(preserve_reuse_cache=True)
        warm = self.index.build_layer_indices(
            0, self.keys.clone(), self.token_indices.clone(), reuse=True
        )

        self.assertFalse(cold.cache_hit)
        self.assertTrue(warm.cache_hit)
        self.assertEqual(cold.fingerprint_input_bytes, warm.fingerprint_input_bytes)
        self.assertIs(self.index.indices[0][0], cold_indices)
        self.assertEqual(self.index.get_reuse_cache_entries(), 1)
        self.assertGreater(self.index.get_reuse_cache_size_bytes(), 0)

    def test_changed_keys_invalidate_cached_indices(self) -> None:
        self.index.build_layer_indices(0, self.keys, self.token_indices, reuse=True)
        old_indices = self.index.indices[0][0]
        self.index.clear(preserve_reuse_cache=True)
        changed = self.keys.clone()
        changed[0, 0, 0] += 1
        result = self.index.build_layer_indices(
            0, changed, self.token_indices, reuse=True
        )

        self.assertFalse(result.cache_hit)
        self.assertIsNot(self.index.indices[0][0], old_indices)
        self.assertEqual(self.index.get_reuse_cache_entries(), 1)

    def test_default_clear_evicts_reuse_cache(self) -> None:
        self.index.build_layer_indices(0, self.keys, self.token_indices, reuse=True)
        self.index.clear()
        self.assertEqual(self.index.get_reuse_cache_entries(), 0)
        self.assertEqual(self.index.get_reuse_cache_size_bytes(), 0)

    def test_content_identity_controls_reuse(self) -> None:
        cold = self.index.build_layer_indices(
            0,
            self.keys,
            self.token_indices,
            reuse=True,
            reuse_identity="prefix-a",
        )
        self.index.clear(preserve_reuse_cache=True)
        warm = self.index.build_layer_indices(
            0,
            self.keys,
            self.token_indices,
            reuse=True,
            reuse_identity="prefix-a",
        )
        self.index.clear(preserve_reuse_cache=True)
        changed_identity = self.index.build_layer_indices(
            0,
            self.keys,
            self.token_indices,
            reuse=True,
            reuse_identity="prefix-b",
        )

        self.assertFalse(cold.cache_hit)
        self.assertTrue(warm.cache_hit)
        self.assertFalse(changed_identity.cache_hit)
        self.assertEqual(warm.fingerprint_input_bytes, 0)

    def test_bfloat16_fingerprint_is_supported(self) -> None:
        fingerprint, size = self.index._fingerprint_layer(
            self.keys.to(torch.bfloat16), self.token_indices
        )
        self.assertEqual(len(fingerprint), 64)
        self.assertEqual(
            size,
            self.keys.numel() * 2
            + self.token_indices.numel() * self.token_indices.element_size(),
        )


if __name__ == "__main__":
    unittest.main()
