"""Independent mathematical and dispatch checks; run with unittest."""

import unittest
import numpy as np
from demo import SLIDE_LOGITS
from moe import SparseMoE


class SparseMoETests(unittest.TestCase):
    def setUp(self):
        self.model = SparseMoE.create()

    def test_presentation_example(self):
        result = self.model.forward(SLIDE_LOGITS[None, :])
        np.testing.assert_array_equal(np.flatnonzero(result.gates[0]), [1, 5])
        np.testing.assert_allclose(result.gates[0, [1, 5]], [0.6224593312, 0.3775406688])
        self.assertEqual(result.expert_evaluations, 2)

    def test_known_expert_outputs_and_skipped_expert(self):
        # Scalar experts f1(x)=2x, f2(x)=3x, f3(x)=NaN if evaluated.
        model = SparseMoE([[2, 1, -1]], np.ones((3, 1, 1)), np.array([[[2]], [[3]], [[4]]]))
        # Poison only the inactive expert after constructor validation.
        model.output_weights[2] = np.nan
        result = model.forward([[1]], k=2)
        expected = (2 * np.exp(2) + 3 * np.exp(1)) / (np.exp(2) + np.exp(1))
        np.testing.assert_allclose(result.outputs, [[expected]])
        self.assertEqual(result.executed_load[2], 0)

    def test_overflow_and_residual(self):
        tokens = np.tile(SLIDE_LOGITS, (8, 1))
        result = self.model.forward(tokens, capacity=2)
        self.assertEqual(result.expert_evaluations, 4)
        self.assertEqual(int(result.requested_load.sum()) - result.expert_evaluations, 12)
        np.testing.assert_array_equal(result.outputs[2:], 0)
        np.testing.assert_array_equal((tokens + result.outputs)[2:], tokens[2:])

    def test_partial_overflow_preserves_original_gate_weight(self):
        model = SparseMoE(np.eye(3), np.ones((3, 3, 1)), np.ones((3, 1, 3)))
        result = model.forward([[3, 2, 1], [3, 1, 2]], k=2, capacity=1)
        np.testing.assert_array_equal(result.accepted[1], [False, False, True])
        np.testing.assert_allclose(result.outputs[1], np.full(3, 6 / (np.e + 1)))

    def test_diverse_counts_and_parameter_storage(self):
        tokens = np.stack([np.roll(SLIDE_LOGITS, shift) for shift in range(8)])
        for k in (1, 2, 8):
            result = self.model.forward(tokens, k)
            self.assertEqual(result.expert_evaluations, 8 * k)
            np.testing.assert_array_equal(result.executed_load, np.full(8, k))
            np.testing.assert_allclose(result.gates.sum(axis=1), 1)
        self.assertEqual(self.model.parameter_count, 2112)

    def test_invalid_inputs(self):
        for k in (0, 9, 1.5, True):
            with self.assertRaises(ValueError):
                self.model.forward([SLIDE_LOGITS], k)
        for capacity in (-1, 1.5):
            with self.assertRaises(ValueError):
                self.model.forward([SLIDE_LOGITS], capacity=capacity)
        for tokens in ([], [[np.nan] * 8], [[1, 2]]):
            with self.assertRaises(ValueError):
                self.model.forward(tokens)


if __name__ == "__main__":
    unittest.main()
