"""Tests for the dated benchmark verification functions."""

import unittest

import numpy as np
import pandas as pd

from verify_publication_benchmarks import classify, scores


class TestPublicationBenchmarks(unittest.TestCase):
    def test_boundaries(self):
        np.testing.assert_array_equal(classify([-.1, -.100001, -.5, -.500001]), [0, 1, 1, 2])

    def test_nonfinite_values_are_unassigned(self):
        np.testing.assert_array_equal(classify([np.nan, np.inf, -np.inf]), [-1, -1, -1])

    def test_uncertain_and_failed_rows(self):
        frame = pd.DataFrame(dict(frequency_thz=[0, -.2, -1, -1, np.nan],
            dft_stable=[True, True, False, True, False],
            status=['complete', 'complete', 'complete', 'complete', 'failed']))
        result = scores(frame)
        self.assertEqual(result['completed'], 4)
        self.assertEqual(result['decision_counts'], [[1, 1, 1], [0, 0, 1]])
        self.assertAlmostEqual(result['accuracy'], 2/3)
        self.assertAlmostEqual(result['balanced_accuracy'], .75)

    def test_missing_dft_class_rejected(self):
        frame = pd.DataFrame(dict(frequency_thz=[0, -.2], dft_stable=[True, False]))
        with self.assertRaises(ValueError):
            scores(frame)


if __name__ == '__main__':
    unittest.main()
