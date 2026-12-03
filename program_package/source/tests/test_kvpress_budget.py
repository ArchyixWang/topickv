import unittest

from scripts.kvpress_budget import (
    compression_ratio_for_target,
    matched_retained_tokens,
    topic_kv_local_tokens,
)


class KVPressBudgetTest(unittest.TestCase):
    def test_topic_kv_local_tokens_matches_middle_offload(self) -> None:
        self.assertEqual(topic_kv_local_tokens(7015, 0.9), 702)
        self.assertEqual(topic_kv_local_tokens(2141, 0.9), 215)

    def test_matched_budget_adds_cpu_retrieval_positions(self) -> None:
        self.assertEqual(matched_retained_tokens(7015, 0.9, 32), 734)
        self.assertEqual(matched_retained_tokens(7015, 0.9, 64), 766)

    def test_compression_ratio_rounds_to_exact_target(self) -> None:
        for prompt_tokens in (2141, 4880, 7015, 7800):
            for budget in (32, 64):
                target = matched_retained_tokens(prompt_tokens, 0.9, budget)
                ratio = compression_ratio_for_target(prompt_tokens, target)
                self.assertEqual(int(prompt_tokens * (1.0 - ratio)), target)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            topic_kv_local_tokens(0, 0.9)
        with self.assertRaises(ValueError):
            matched_retained_tokens(100, 0.9, -1)
        with self.assertRaises(ValueError):
            compression_ratio_for_target(100, 0)


if __name__ == "__main__":
    unittest.main()
