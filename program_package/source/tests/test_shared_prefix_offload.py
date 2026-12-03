from __future__ import annotations

import unittest

import torch

from kv_offload.offload_manager import HybridKVCacheManager


class SharedPrefixOffloadSelectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = HybridKVCacheManager.__new__(HybridKVCacheManager)
        self.manager.offload_ratio = 0.5

    def test_middle_selection_stays_inside_eligible_prefix(self) -> None:
        indices = self.manager._select_offload_indices(
            seq_len=100,
            eligible_seq_len=60,
            strategy="middle",
        )
        self.assertEqual(indices.numel(), 30)
        self.assertEqual(indices[0].item(), 15)
        self.assertEqual(indices[-1].item(), 44)
        self.assertTrue(torch.all(indices < 60))

    def test_first_selection_stays_inside_eligible_prefix(self) -> None:
        indices = self.manager._select_offload_indices(
            seq_len=100,
            eligible_seq_len=60,
            strategy="first",
        )
        self.assertTrue(torch.equal(indices, torch.arange(30)))

    def test_eligible_prefix_is_clamped_to_sequence(self) -> None:
        indices = self.manager._select_offload_indices(
            seq_len=20,
            eligible_seq_len=100,
            strategy="middle",
        )
        self.assertEqual(indices.numel(), 10)
        self.assertTrue(torch.all(indices < 20))


if __name__ == "__main__":
    unittest.main()
