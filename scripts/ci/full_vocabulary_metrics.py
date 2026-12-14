"""Shared complete-vocabulary, temperature-one accuracy observations.

The original long-canary FP64 KL(reference || candidate) equation lives here so
short diagnostics and corpus scoring cannot silently choose different tails or
temperatures. This module computes observations only: it owns no thresholds,
model/reference loading, token timeline, backend policy or acceptance verdict.
Callers must authenticate original row positions and vocabulary before calling.
Ties always prefer the smaller token ID, including at the top-five boundary.

``top_five_mass_displacement`` is one additional deterministic observation: how
much full-vocabulary probability mass a top-five change moves, split by
reference mass that left the reference top five and compared-arm mass that
entered it. It is reporting only and owns no limit.

``prompt_balanced_interval`` is the one aggregate observation here. It reports
how well a prompt-balanced mean is determined by the prompts that were scored.
It is reporting only: it applies no limit and contributes to no verdict.
"""
import math

## Two-sided coverage of every reported interval. A reporting convention, not a limit.
INTERVAL_CONFIDENCE = 0.95
# 0.975 Student-t quantiles for 1..30 degrees of freedom (inverse regularized
# incomplete beta at 40 digits). Larger samples use the series in _t_quantile.
_T975 = (12.706204736174705, 4.3026527297494639, 3.1824463052837096, 2.7764451051977944,
         2.5705818356363155, 2.44691185114497, 2.3646242515927853, 2.3060041352041667,
         2.2621571627982055, 2.2281388519862747, 2.2009851600916399, 2.1788128296672289,
         2.1603686564627925, 2.1447866879178038, 2.1314495455597757, 2.1199052992212547,
         2.1098155778333171, 2.1009220402410385, 2.0930240544083098, 2.0859634472658648,
         2.0796138447276804, 2.0738730679040262, 2.0686576104190487, 2.0638985616280258,
         2.0595385527532977, 2.0555294386428732, 2.0518305164802856, 2.0484071417952452,
         2.0452296421327043, 2.0422724563012383)
_Z975 = 1.9599639845400542


def _row(values, vocabulary):
    """Validate one complete real numeric row before converting its FP64 view.

    Masked, boolean, complex, textual and object arrays are not logit evidence.
    No squeezing, flattening, vocabulary trimming or nonfinite repair is allowed.
    The declared vocabulary independently detects equally truncated input rows.
    """
    import numpy as np
    if np.ma.isMaskedArray(values):
        raise ValueError('Masked logit evidence is incomplete')
    try:
        original = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise ValueError('Invalid complete logit row') from error
    if original.ndim != 1 or original.shape != (vocabulary,) or original.dtype.kind not in 'fiu':
        raise ValueError('Invalid complete logit row geometry or numeric type')
    with np.errstate(over='ignore', invalid='ignore'):
        result = np.asarray(original, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite complete logit row')
    return result


def _log_probabilities(logits):
    """Normalize in FP64 with the original canary's max-shifted equation.

    Exponent underflow to zero is representational, not an arbitrary probability
    cutoff. A finite row whose log range cannot be represented in FP64 fails
    explicitly rather than manufacturing finite KL from an undefined product.
    """
    import numpy as np
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        shifted = logits - np.max(logits)
        normalized = shifted - np.log(np.exp(shifted).sum())
    if not np.isfinite(normalized).all():
        raise ValueError('Logit range exceeds finite FP64 normalization')
    return normalized


def _top_ids(logits, count):
    """Select a small top set in linear work with explicit token-ID tie order.

    Partition finds only the cutoff value; all strictly greater entries and the
    lowest-ID ties fill the exact selected width. Sorting only those few entries
    avoids a full-vocabulary sort for every corpus row.
    """
    import numpy as np
    cutoff = np.partition(logits, logits.size - count)[logits.size - count]
    higher = np.flatnonzero(logits > cutoff)
    ties = np.flatnonzero(logits == cutoff)[:count - higher.size]
    chosen = np.concatenate((higher, ties))
    return chosen[np.lexsort((chosen, -logits[chosen]))]


def full_vocabulary_metrics(reference, candidate, *, vocabulary):
    """Observe aligned complete rows without applying an accuracy policy.

    Args:
        reference: Original reference logits, one real finite numeric vector.
        candidate: Candidate logits for the same original position/vocabulary.
        vocabulary: Independently authenticated integer extent, at least two.
    Returns:
        JSON-compatible observations. Legacy keys ``kl_nats``,
        ``total_variation`` and ``top1_same`` retain their meanings. Additional
        fields describe deterministic top-five intersection, reference entropy,
        reference top-one logit/probability margins, and probability errors.
        ``top5_width`` records available vocabulary slots; ``top5_overlap`` is
        intersection/5 only when vocabulary>=5; it is None for tiny legacy
        fixture vocabularies, which cannot supply a complete top-five set.
        Probability error at reference top1 is signed candidate minus reference;
        max/mean absolute errors compare all original vocabulary probabilities.
    Raises:
        ValueError: Incomplete/malformed/nonfinite rows, invalid vocabulary, or
            an arithmetic result not representable as finite FP64 evidence.
    """
    import numpy as np
    if type(vocabulary) is not int or vocabulary < 2:
        raise ValueError('Explicit complete vocabulary of at least two required')
    p = _row(reference, vocabulary)
    q = _row(candidate, vocabulary)
    lp, lq = _log_probabilities(p), _log_probabilities(q)
    probability = np.exp(lp)
    candidate_probability = np.exp(lq)
    # Preserve the original canary equation and reduction for ordinary finite
    # ranges. There is no positive-probability threshold or tail truncation.
    with np.errstate(over='ignore', invalid='ignore'):
        divergence = float(np.dot(probability, lp - lq))
    if not math.isfinite(divergence) or divergence < -1e-12:
        raise ValueError('Invalid KL arithmetic')
    delta = candidate_probability - probability
    reference_top = _top_ids(p, min(5, vocabulary))
    candidate_top = _top_ids(q, min(5, vocabulary))
    first, second = map(int, reference_top[:2])
    with np.errstate(over='ignore', invalid='ignore'):
        logit_margin = float(p[first] - p[second])
    if not math.isfinite(logit_margin):
        raise ValueError('Top1 margin exceeds finite FP64 arithmetic')
    return dict(
        kl_nats=max(0., divergence),
        total_variation=float(np.abs(probability - candidate_probability).sum() / 2),
        top1_same=bool(np.argmax(p) == np.argmax(q)),
        top5_overlap=(len(set(map(int, reference_top)) & set(map(int, candidate_top))) / 5.
                      if vocabulary >= 5 else None),
        top5_width=min(5, vocabulary),
        reference_top5_ids=reference_top.tolist(),
        candidate_top5_ids=candidate_top.tolist(),
        reference_entropy_nats=float(-np.dot(probability, lp)),
        reference_top1_logit_margin=logit_margin,
        reference_top1_probability_margin=float(probability[first] - probability[second]),
        reference_top1_probability=float(probability[first]),
        candidate_probability_at_reference_top1=float(candidate_probability[first]),
        reference_top1_probability_error=float(delta[first]),
        max_probability_error=float(np.max(np.abs(delta))),
        mean_absolute_probability_error=float(np.mean(np.abs(delta))))


def top_five_mass_displacement(reference, candidate, *, vocabulary):
    """Observe the probability mass a top-five change moves (FP64, deterministic).

    The compared arm's top five is matched against the reference top five with
    the same complete-row validation, the same max-shifted FP64 normalization
    and the same explicit token-ID tie order as ``full_vocabulary_metrics``.
    Reporting only: this applies no limit and contributes to no verdict.

    * ``reference_top5_mass_displaced``: reference probability mass of
      reference top-five tokens the compared arm's top five no longer contains
      (mass that left the reference winner set). A confident reference winner
      knocked out of the compared top five contributes its own winning
      probability here; a tiny tail swap contributes only the tail mass.
    * ``candidate_top5_mass_entered``: compared-arm probability mass of tokens
      its top five newly contains that the reference top five did not have.

    The two directions stay separate so a tail swap (tiny on both sides) is
    distinguishable from a winner confusion (large displaced reference mass at
    a tiny entered arm mass).

    Args:
        reference: Original reference logits, one real finite numeric vector.
        candidate: Compared-arm logits for the same original position/vocabulary.
        vocabulary: Independently authenticated integer extent, at least two.
    Returns:
        JSON-compatible dict with the two observed masses.
    Raises:
        ValueError: Incomplete/malformed/nonfinite rows, invalid vocabulary, or
            an arithmetic result not representable as finite FP64 evidence.
    """
    import numpy as np
    if type(vocabulary) is not int or vocabulary < 2:
        raise ValueError('Explicit complete vocabulary of at least two required')
    p = _row(reference, vocabulary)
    q = _row(candidate, vocabulary)
    probability = np.exp(_log_probabilities(p))
    candidate_probability = np.exp(_log_probabilities(q))
    reference_top = set(map(int, _top_ids(p, min(5, vocabulary))))
    candidate_top = set(map(int, _top_ids(q, min(5, vocabulary))))
    # Sorted original token IDs keep the fsum reduction order deterministic.
    displaced = sorted(reference_top - candidate_top)
    entered = sorted(candidate_top - reference_top)
    return dict(
        reference_top5_mass_displaced=float(math.fsum(probability[displaced])),
        candidate_top5_mass_entered=float(math.fsum(candidate_probability[entered])))


def _t_quantile(degrees):
    """Return the 0.975 Student-t quantile for a positive integer degree count.

    Degrees 1..30 are tabulated. Beyond that the Cornish-Fisher series about
    the normal quantile is used; its error is below 3e-8 from 31 degrees up.
    """
    if degrees <= len(_T975):
        return _T975[degrees - 1]
    z = _Z975
    terms = ((z**3 + z) / 4, (5*z**5 + 16*z**3 + 3*z) / 96,
             (3*z**7 + 19*z**5 + 17*z**3 - 15*z) / 384,
             (79*z**9 + 776*z**7 + 1482*z**5 - 1920*z**3 - 945*z) / 92160)
    return z + math.fsum(term / degrees**(power + 1) for power, term in enumerate(terms))


def prompt_balanced_interval(prompts, *, minimum=None, maximum=None):
    """Report how well the scored prompts determine one prompt-balanced mean.

    The prompt is the sampling unit: rows of one prompt (for example its decode
    offsets) are averaged first, so a long continuation gets one vote. The mean
    uses the same arithmetic as the panel summaries (fsum of per-prompt fsum
    means), so it equals their published value bit for bit.

    The interval is the two-sided Student-t interval over the prompt means. It
    treats prompts as independent draws from the workload of interest. With two
    prompts the quantile is 12.7, so the interval is honestly wide.

    Args:
        prompts: dict of prompt identity to a non-empty list of finite numbers.
            Booleans count as 0/1 (top-one agreement).
        minimum, maximum: optional known range of the metric (0 for KL, 0..1 for
            agreement). Interval ends outside it are clipped; the mean never is.
    Returns:
        JSON-compatible dict. ``status`` is one of:
        ``insufficient_data``: one prompt; spread and interval are None.
        ``no_observed_spread``: every prompt mean is equal. The zero-width
            interval describes this sample only and bounds nothing else.
        ``estimated``: spread, standard error and interval are reported.
    Raises:
        ValueError: empty input, an empty prompt, or a non-finite/non-real value.
    """
    if type(prompts) is not dict or not prompts:
        raise ValueError('At least one scored prompt is required')
    means = []
    rows = 0
    for values in prompts.values():
        if type(values) not in (list, tuple) or not values:
            raise ValueError('Every prompt needs at least one scored row')
        if any(type(v) not in (bool, int, float) or not math.isfinite(v) for v in values):
            raise ValueError('Nonfinite or non-real prompt observation')
        means.append(math.fsum(values) / len(values))
        rows += len(values)
    count = len(means)
    try:
        mean = math.fsum(means) / count
    except OverflowError as error:
        raise ValueError('Prompt mean exceeds finite FP64 arithmetic') from error
    result = dict(prompt_count=count, row_count=rows, mean=mean, prompt_standard_deviation=None,
                  standard_error=None, confidence=INTERVAL_CONFIDENCE, interval_low=None,
                  interval_high=None, status='insufficient_data')
    if count < 2:
        return result
    try:
        deviation = math.sqrt(math.fsum((value - mean)**2 for value in means) / (count - 1))
    except OverflowError as error:
        raise ValueError('Prompt spread exceeds finite FP64 arithmetic') from error
    error = deviation / math.sqrt(count)
    half = _t_quantile(count - 1) * error
    low, high = mean - half, mean + half
    if not all(map(math.isfinite, (mean, deviation, low, high))):
        raise ValueError('Prompt spread exceeds finite FP64 arithmetic')
    if minimum is not None:
        low = max(low, minimum)
    if maximum is not None:
        high = min(high, maximum)
    result.update(prompt_standard_deviation=deviation, standard_error=error, interval_low=low,
                  interval_high=high, status='estimated' if deviation > 0 else 'no_observed_spread')
    return result
