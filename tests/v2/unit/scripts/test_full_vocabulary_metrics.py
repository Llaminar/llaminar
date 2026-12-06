#!/usr/bin/env python3
"""Device-free full-vocabulary observations, tie policy and legacy API proofs.

Fixtures are tiny authored logits, never model files or regenerated references.
Tests exercise the actual shared module and corpus compatibility wrapper; none
apply model acceptance limits or certify an inference backend.
"""
from pathlib import Path
import math
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'scripts/ci'))
import numpy as np
import full_vocabulary_metrics as shared
from full_vocabulary_metrics import full_vocabulary_metrics, prompt_balanced_interval


class FullVocabularyMetricsTests(unittest.TestCase):
    """Verify one authority for finite full-tail FP64 observations and extents."""

    def metrics(self, reference, candidate, vocabulary=6):
        """Call the actual module with the fixture's independent complete extent."""
        return full_vocabulary_metrics(reference, candidate, vocabulary=vocabulary)

    def test_equal_distributions_and_reference_entropy(self):
        """Exact matching rows have zero errors and known uniform entropy."""
        result = self.metrics(np.zeros(6), np.zeros(6))
        self.assertEqual(result['kl_nats'], 0.)
        self.assertEqual(result['total_variation'], 0.)
        self.assertTrue(result['top1_same'])
        self.assertEqual(result['top5_overlap'], 1.)
        self.assertEqual(result['reference_top5_ids'], [0, 1, 2, 3, 4])
        self.assertEqual(result['candidate_top5_ids'], [0, 1, 2, 3, 4])
        self.assertAlmostEqual(result['reference_entropy_nats'], math.log(6))
        for key in ['reference_top1_logit_margin', 'reference_top1_probability_margin',
                    'reference_top1_probability_error', 'max_probability_error',
                    'mean_absolute_probability_error']:
            self.assertEqual(result[key], 0., key)

    def test_constant_shift_retains_distribution_metrics(self):
        """Independent row offsets do not create probability or ranking error."""
        p = np.array([4., 3., 2., 1., 0., -1.])
        q = np.array([3., 4., 2., 0., 1., -1.])
        a = self.metrics(p, q)
        b = self.metrics(p + 1024., q - 2048.)
        self.assertEqual(a, b)

    def test_same_argmax_can_hide_large_probability_error(self):
        """Correct top1 alone cannot stand in for a complete distribution check."""
        p = [math.log(9.), 0., -100., -100., -100., -100.]
        q = [math.log(1.01), 0., -100., -100., -100., -100.]
        result = self.metrics(p, q)
        self.assertTrue(result['top1_same'])
        self.assertGreater(result['kl_nats'], .3)
        self.assertGreater(result['total_variation'], .39)
        self.assertLess(result['reference_top1_probability_error'], -.39)
        self.assertGreater(result['max_probability_error'], .39)

    def test_near_tie_argmax_flip_has_tiny_distribution_drift(self):
        """A discontinuous rank flip can accompany negligible full-tail error."""
        eps = 1e-7
        result = self.metrics([eps, 0., -50., -50., -50., -50.],
                              [0., eps, -50., -50., -50., -50.])
        self.assertFalse(result['top1_same'])
        self.assertLess(result['kl_nats'], 1e-12)
        self.assertLess(result['total_variation'], 1e-6)
        self.assertEqual(result['reference_top1_logit_margin'], eps)
        self.assertGreater(result['reference_top1_probability_margin'], 0.)

    def test_exact_top5_intersection_and_cutoff_tie(self):
        """Lowest original token ID wins equal logits at the selected boundary."""
        result = self.metrics([7., 6., 5., 4., 3., 3.],
                              [7., 6., 5., 4., 2., 3.])
        self.assertEqual(result['reference_top5_ids'], [0, 1, 2, 3, 4])
        self.assertEqual(result['candidate_top5_ids'], [0, 1, 2, 3, 5])
        self.assertEqual(result['top5_overlap'], .8)
        self.assertEqual(result['top5_width'], 5)
        # Same set under a different order retains full intersection evidence.
        reordered = self.metrics([7., 6., 5., 4., 3., 0.],
                                 [3., 4., 5., 6., 7., 0.])
        self.assertFalse(reordered['top1_same'])
        self.assertEqual(reordered['top5_overlap'], 1.)

    def test_extreme_finite_logits_and_representational_underflow(self):
        """No probability floor or tail cut is needed for large finite ranges."""
        large = float(np.finfo(np.float32).max)
        p = np.array([large, 0., -large, -1., -2., -3.])
        q = np.array([0., large, -large, -1., -2., -3.])
        same = self.metrics(p, p)
        self.assertEqual(same['kl_nats'], 0.)
        self.assertEqual(same['reference_entropy_nats'], 0.)
        different = self.metrics(p, q)
        self.assertEqual(different['kl_nats'], large)
        self.assertEqual(different['total_variation'], 1.)
        self.assertFalse(different['top1_same'])
        self.assertTrue(all(math.isfinite(different[k]) for k in
                            ['kl_nats', 'total_variation', 'reference_entropy_nats',
                             'reference_top1_logit_margin', 'max_probability_error']))

    def test_positive_subthreshold_reference_tail_is_not_trimmed(self):
        """Retain a real contribution below the old short-helper1e-10 cutoff."""
        p = np.array([0., -25., -50., -60., -70., -80.])
        q = np.array([0., -50., -50., -60., -70., -80.])
        result = self.metrics(p, q)
        def log_probabilities(x):
            """Closed fixture equation, not a second production scorer."""
            return x - np.log(np.exp(x).sum())
        lp, lq = log_probabilities(p), log_probabilities(q)
        expected = float(np.dot(np.exp(lp), lp - lq))
        self.assertGreater(result['kl_nats'], 1e-10)
        self.assertAlmostEqual(result['kl_nats'], expected, places=20)

    def test_declared_extent_rejects_even_equally_truncated_rows(self):
        """Matching shortened payloads cannot manufacture a full-vocab result."""
        for p, q in [(np.zeros(5), np.zeros(5)), (np.zeros(6), np.zeros(5)),
                     (np.zeros((1, 6)), np.zeros(6)), (np.zeros(6), np.zeros((6, 1))),
                     (np.array(0.), np.array(0.)), ([], [])]:
            with self.subTest(reference_shape=np.shape(p), candidate_shape=np.shape(q)):
                with self.assertRaises(ValueError):
                    self.metrics(p, q)
        for vocabulary in [True, False, 1, 0, -1, 6., '6', None]:
            with self.subTest(vocabulary=vocabulary):
                with self.assertRaises(ValueError):
                    self.metrics(np.zeros(6), np.zeros(6), vocabulary=vocabulary)

    def test_invalid_type_nonfinite_and_masked_rows_fail_on_either_side(self):
        """No coercion from invalid evidence or repair of either original row."""
        malformed = [np.zeros(6, dtype=bool), np.zeros(6, dtype=complex),
                     ['0'] * 6, np.array([0.] * 6, dtype=object),
                     np.ma.array(np.zeros(6), mask=[0, 0, 0, 0, 0, 1])]
        for value in [math.nan, math.inf, -math.inf]:
            row = np.zeros(6)
            row[5] = value
            malformed.append(row)
        for bad in malformed:
            for p, q in [(bad, np.zeros(6)), (np.zeros(6), bad)]:
                with self.subTest(dtype=str(getattr(bad, 'dtype', type(bad)))):
                    with self.assertRaises(ValueError):
                        self.metrics(p, q)

    def test_unrepresentable_fp64_range_fails_explicitly(self):
        """Finite inputs cannot legitimize an infinite/undefined metric result."""
        large = float(np.finfo(np.float64).max)
        with self.assertRaisesRegex(ValueError, 'FP64'):
            self.metrics([large, -large, 0., 1., 2., 3.], np.zeros(6))


class PromptBalancedIntervalTests(unittest.TestCase):
    """The interval reports sampling uncertainty only; it holds no limit or verdict."""

    @staticmethod
    def student_cdf(value, degrees, steps=40000):
        """Integrate the Student-t density by Simpson's rule, independent of the module."""
        scale = math.exp(math.lgamma((degrees + 1) / 2) - math.lgamma(degrees / 2)) / math.sqrt(degrees * math.pi)
        density = lambda t: scale * (1 + t * t / degrees) ** (-(degrees + 1) / 2)
        width = value / steps
        inner = math.fsum((4 if i % 2 else 2) * density(i * width) for i in range(1, steps))
        return .5 + width / 3 * (density(0.) + inner + density(value))

    def test_tabulated_and_series_quantiles_match_the_integrated_density(self):
        """Every table entry and the large-sample series are 0.975 quantiles."""
        for degrees in range(1, 31):
            self.assertAlmostEqual(self.student_cdf(shared._t_quantile(degrees), degrees), .975, places=10, msg=degrees)
        for degrees in (31, 60, 1000):
            self.assertAlmostEqual(self.student_cdf(shared._t_quantile(degrees), degrees), .975, places=8, msg=degrees)
        self.assertGreater(shared._t_quantile(30), shared._t_quantile(31))
        self.assertAlmostEqual(shared._t_quantile(10**9), 1.959963984540054, places=8)

    def test_prompt_is_the_unit_and_mean_uses_summary_arithmetic(self):
        """Rows of one prompt are averaged first; counts and spread are explicit."""
        result = prompt_balanced_interval({'a': [.1, .3], 'b': [.6]}, minimum=0.)
        first = math.fsum([.1, .3]) / 2
        self.assertEqual(result['mean'], math.fsum([first, .6]) / 2)
        self.assertEqual((result['prompt_count'], result['row_count']), (2, 3))
        self.assertEqual((result['status'], result['confidence']), ('estimated', .95))
        self.assertAlmostEqual(result['prompt_standard_deviation'], abs(first - .6) / math.sqrt(2))
        self.assertAlmostEqual(result['standard_error'], abs(first - .6) / 2)
        # Two prompts: the 12.7 quantile makes the interval wider than the mean.
        self.assertEqual(result['interval_low'], 0.)
        self.assertAlmostEqual(result['interval_high'], result['mean'] + 12.706204736174705 * result['standard_error'])
        unbounded = prompt_balanced_interval({'a': [.1, .3], 'b': [.6]})
        self.assertAlmostEqual(unbounded['interval_low'], result['mean'] - 12.706204736174705 * result['standard_error'])
        self.assertEqual(unbounded['mean'], result['mean'])

    def test_more_rows_of_the_same_prompts_do_not_narrow_the_interval(self):
        """A long continuation is one vote, so repeated rows add no certainty."""
        short = prompt_balanced_interval({'a': [.25], 'b': [.5], 'c': [1.]})
        long = prompt_balanced_interval({'a': [.25] * 64, 'b': [.5] * 64, 'c': [1.] * 64})
        self.assertEqual(long['row_count'], 192)
        for key in ('mean', 'prompt_standard_deviation', 'standard_error', 'interval_low', 'interval_high'):
            self.assertEqual(short[key], long[key], key)
        many = prompt_balanced_interval({str(i): [.25, .5, 1.][i % 3:i % 3 + 1] for i in range(48)})
        self.assertLess(many['interval_high'] - many['interval_low'], (short['interval_high'] - short['interval_low']) / 8)

    def test_one_prompt_is_insufficient_and_equal_prompts_bound_nothing(self):
        """Missing spread is reported as such, never as a zero-width certainty."""
        single = prompt_balanced_interval({'only': [True, False, True]}, minimum=0., maximum=1.)
        self.assertEqual((single['status'], single['prompt_count'], single['row_count']), ('insufficient_data', 1, 3))
        self.assertAlmostEqual(single['mean'], 2 / 3)
        for key in ('prompt_standard_deviation', 'standard_error', 'interval_low', 'interval_high'):
            self.assertIsNone(single[key], key)
        equal = prompt_balanced_interval({'a': [1, 1], 'b': [True]}, minimum=0., maximum=1.)
        self.assertEqual(equal['status'], 'no_observed_spread')
        self.assertEqual((equal['mean'], equal['interval_low'], equal['interval_high']), (1., 1., 1.))
        clipped = prompt_balanced_interval({'a': [1.], 'b': [.5]}, minimum=0., maximum=1.)
        self.assertEqual((clipped['mean'], clipped['interval_low'], clipped['interval_high']), (.75, 0., 1.))

    def test_empty_nonfinite_and_non_numeric_observations_fail(self):
        """Incomplete evidence cannot become an interval."""
        for bad in ({}, [], None, {'a': []}, {'a': [1.], 'b': ()}, {'a': [float('nan')]}, {'a': [float('inf')]},
                    {'a': ['1']}, {'a': [None]}, {'a': 1.}, {'a': [1 + 0j]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                prompt_balanced_interval(bad)
        with self.assertRaisesRegex(ValueError, 'FP64'):
            prompt_balanced_interval({'a': [1e308], 'b': [-1e308]})


if __name__ == '__main__':
    unittest.main()
