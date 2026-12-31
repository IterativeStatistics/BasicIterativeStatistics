import unittest

import numpy as np

from iterative_stats.iterative_extrema import IterativeExtrema
from iterative_stats.utils.logger import logger


class TestAbstractIterativeStatistics(unittest.TestCase):
    def test_one_sided_scalar_streams(self):
        for sample in ([4.0, 3.0, 9.0], [-6.0, -1.0, -4.0]):
            stats = IterativeExtrema()
            for x in sample:
                stats.increment(x)
            np.testing.assert_array_equal(stats.get_min(), [min(sample)])
            np.testing.assert_array_equal(stats.get_max(), [max(sample)])
            self.assertEqual(stats.get_iteration(), len(sample))

    def test_restore_after_first_observation(self):
        stats = IterativeExtrema(dim=3)
        data = np.array([4.0, -6.0, 0.0])
        stats.increment(data)
        data[:] = 100.0
        restored = IterativeExtrema(dim=3, state=stats.save_state())
        restored.increment(np.array([7.0, -8.0, 5.0]))
        np.testing.assert_array_equal(restored.get_min(), [4.0, -8.0, 0.0])
        np.testing.assert_array_equal(restored.get_max(), [7.0, -6.0, 5.0])
        self.assertEqual(restored.get_iteration(), 2)

    def test_restore_observed_zero(self):
        stats = IterativeExtrema()
        stats.increment(0.0)
        restored = IterativeExtrema(state=stats.save_state())
        restored.increment(3.0)
        np.testing.assert_array_equal(restored.get_min(), [0.0])
        self.assertEqual(restored.get_iteration(), 2)

    def test_restore_legacy_extrema_with_zero_iterations(self):
        state = {"iteration": 0, "state_min": np.array([-3.0]), "state": np.array([9.0])}
        stats = IterativeExtrema(state=state)
        stats.increment(2.0)
        np.testing.assert_array_equal(stats.get_min(), [-3.0])
        np.testing.assert_array_equal(stats.get_max(), [9.0])

    def test_increment(self):
        sample = np.array([10.0, 11.0, 12.0, 13.0, 16.0, -12.2])
        gt_min = np.min(sample)
        gt_max = np.max(sample)
        iterative_stats = IterativeExtrema(dim=1)
        for x in sample:
            iterative_stats.increment(x)
        logger.info(f" min={iterative_stats.get_min()}, max= {iterative_stats.get_max()}")
        self.assertAlmostEqual(gt_min, iterative_stats.get_min(), delta=10e-2)
        self.assertAlmostEqual(gt_max, iterative_stats.get_max(), delta=10e-2)

    def test_increment_fault_tolerance(self):
        sample = np.array([10.0, 11.0, 12.0, 13.0, 16.0, -12.2])
        gt_min = np.min(sample)
        gt_max = np.max(sample)
        iterative_stats = IterativeExtrema(dim=1)
        for x in sample[:3]:
            iterative_stats.increment(x)
        state = iterative_stats.save_state()
        iterative_stats_ft = IterativeExtrema(dim=1, state=state)
        for x in sample[3:]:
            iterative_stats_ft.increment(x)
        logger.info(f" min={iterative_stats_ft.get_min()}, max= {iterative_stats_ft.get_max()}")
        self.assertAlmostEqual(gt_min, iterative_stats_ft.get_min(), delta=10e-2)
        self.assertAlmostEqual(gt_max, iterative_stats_ft.get_max(), delta=10e-2)

    def test_increment_multidim(self):
        delta = 1.0e-10
        sample = np.array(
            [
                [10.0, 11.0, 12.0, 13.0, 16.0, -12.2],
                [1.0 + delta, 1.0 + 2.0 * delta, 1.0 + 3 * delta, 13.0, 16.0, -12.2],
            ]
        )
        sample = np.transpose(sample)
        gt_min = np.min(sample, axis=0)
        gt_max = np.max(sample, axis=0)
        iterative_stats = IterativeExtrema(dim=2)
        for x in sample:
            iterative_stats.increment(x)
        logger.info(f" min={iterative_stats.get_min()}, max= {iterative_stats.get_max()}")
        res = np.allclose(gt_min, iterative_stats.get_min(), atol=10e-10)
        self.assertTrue(res)

        res = np.allclose(gt_max, iterative_stats.get_max(), atol=10e-10)
        self.assertTrue(res)

    def test_increment_fault_tolerance_multidim(self):
        delta = 1.0e-10
        sample = np.array(
            [
                [10.0, 11.0, 12.0, 13.0, 16.0, -12.2],
                [1.0 + delta, 1.0 + 2.0 * delta, 1.0 + 3 * delta, 13.0, 16.0, -12.2],
            ]
        )
        sample = np.transpose(sample)
        gt_min = np.min(sample, axis=0)
        gt_max = np.max(sample, axis=0)
        iterative_stats = IterativeExtrema(dim=2)

        for x in sample[:3]:
            iterative_stats.increment(x)
        state = iterative_stats.save_state()
        iterative_stats_ft = IterativeExtrema(dim=2, state=state)

        for x in sample[3:]:
            iterative_stats_ft.increment(x)
        logger.info(f" min={iterative_stats_ft.get_min()}, max= {iterative_stats_ft.get_max()}")
        res = np.allclose(gt_min, iterative_stats_ft.get_min(), atol=10e-10)
        self.assertTrue(res)

        res = np.allclose(gt_max, iterative_stats_ft.get_max(), atol=10e-10)
        self.assertTrue(res)
