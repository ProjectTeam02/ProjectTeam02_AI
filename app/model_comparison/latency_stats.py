# 파일 역할: 응답 시간 표본의 신뢰구간과 조합 사이의 짝 비교 판정을 계산한다.
"""Confidence intervals and paired comparisons for latency samples.

- Samples are right-skewed, so percentiles are compared, not means.
- Samples of one case in one time block resemble each other. The bootstrap
  therefore resamples (time block, case) units, not rows.
- A timeout is a sample of "at least the limit". A statistic at or above the
  smallest limit is reported as a lower bound, never as a number.
- Combinations are compared on pairs of the same case and repetition. The
  interval is a bootstrap interval. The p-value comes from a signed-rank test
  that flips whole units, which is exact when two combinations behave the same.
  In simulations with 10-27 units, bootstrap p-values called equal combinations
  different far too often. Holm's method corrects for the number of comparisons.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Hashable, Mapping

import numpy as np

# Fewest samples for which the percentile is not simply the maximum. It does not
# make the estimate stable; that is what the confidence interval shows.
MIN_SAMPLES = {"p50": 1, "p95": 20, "p99": 100}
# With fewer units the resamples repeat each other and intervals are too narrow.
MIN_UNITS = 10
CONFIDENCE = 0.95

FASTER = "빠름"
SLOWER = "느림"
NOT_DISTINGUISHED = "구분되지 않음"
UNDECIDABLE = "판단할 수 없음"

Unit = Hashable
PairKey = Hashable


@dataclass(frozen=True, slots=True)
class Sample:
    """One measured call. ``censored`` means "at least ``value``"."""

    value: float
    unit: Unit
    pair: PairKey
    censored: bool = False


@dataclass(frozen=True, slots=True)
class Estimate:
    """``value`` is a lower bound when ``at_least`` is set."""

    value: float
    at_least: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {"value": round(self.value, 1), "at_least": self.at_least}


def nearest_rank_index(count: int, percentile: float) -> int:
    return max(1, math.ceil(percentile * count))


def _limit(samples: list[Sample]) -> float:
    return min((s.value for s in samples if s.censored), default=math.inf)


def _estimate(value: float, limit: float) -> Estimate:
    return Estimate(float(value), at_least=bool(value >= limit))


def describe(samples: list[Sample]) -> dict[str, Any]:
    """Distribution of one combination. Keys without a usable value are None."""
    values = sorted(s.value for s in samples)
    count = len(values)
    result: dict[str, Any] = dict.fromkeys(
        ("p50", "p95", "p99", "mean", "stdev", "iqr", "p95_p50_ratio", "min", "max")
    )
    result["n"] = count
    if not count:
        return result
    limit = _limit(samples)
    points = {"p50": statistics.median(values), "min": values[0], "max": values[-1]}
    for name, percentile in (("p95", 0.95), ("p99", 0.99)):
        if count >= MIN_SAMPLES[name]:
            points[name] = values[nearest_rank_index(count, percentile) - 1]
    for name, value in points.items():
        result[name] = _estimate(value, limit)
    censored = limit < math.inf
    result["mean"] = Estimate(statistics.fmean(values), at_least=censored)
    if count > 1 and not censored:
        # The spread of "at least" values is unknown in either direction.
        result["stdev"] = statistics.stdev(values)
    q1, q3 = (values[nearest_rank_index(count, p) - 1] for p in (0.25, 0.75))
    if q3 < limit:
        result["iqr"] = q3 - q1
    p95 = result["p95"]
    if p95 is not None and not p95.at_least and points["p50"] > 0:
        result["p95_p50_ratio"] = p95.value / points["p50"]
    return result


# --- 부트스트랩 ------------------------------------------------------------------


def _resampled_weights(
    units: list[Unit], resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """How often each row appears in each resample of whole units."""
    codes = {unit: index for index, unit in enumerate(dict.fromkeys(units))}
    count = len(codes)
    drawn = rng.integers(0, count, size=(resamples, count))
    per_unit = np.zeros((resamples, count), dtype=np.int32)
    np.add.at(per_unit, (np.arange(resamples)[:, None], drawn), 1)
    return per_unit[:, [codes[unit] for unit in units]]


def _weighted_ranks(
    ordered: np.ndarray, weights: np.ndarray, ranks: np.ndarray
) -> np.ndarray:
    """The ``ranks``-th smallest value of every resample."""
    cumulative = np.cumsum(weights, axis=1)
    return ordered[np.argmax(cumulative >= ranks[:, None], axis=1)]


def bootstrap(
    values: list[float],
    units: list[Unit],
    percentile: float | None,
    *,
    resamples: int,
    seed: int,
) -> np.ndarray:
    """Resampled medians, or nearest-rank percentiles when one is given."""
    order = np.argsort(np.asarray(values, dtype=float), kind="stable")
    ordered = np.asarray(values, dtype=float)[order]
    weights = _resampled_weights(units, resamples, np.random.default_rng(seed))
    weights = weights[:, order]
    totals = weights.sum(axis=1)
    if percentile is None:
        lower = _weighted_ranks(ordered, weights, (totals + 1) // 2)
        upper = _weighted_ranks(ordered, weights, totals // 2 + 1)
        return (lower + upper) / 2
    ranks = np.maximum(1, np.ceil(percentile * totals)).astype(int)
    return _weighted_ranks(ordered, weights, ranks)


def _interval(replicates: np.ndarray) -> tuple[float, float]:
    tail = (1 - CONFIDENCE) / 2
    low, high = np.quantile(replicates, [tail, 1 - tail])
    return float(low), float(high)


def confidence_interval(
    samples: list[Sample], name: str, *, resamples: int, seed: int
) -> tuple[Estimate, Estimate] | None:
    """95% interval of P50 or P95; None when samples or units are too few."""
    units = [s.unit for s in samples]
    if len(samples) < MIN_SAMPLES[name] or len(set(units)) < MIN_UNITS:
        return None
    percentile = None if name == "p50" else 0.95
    replicates = bootstrap(
        [s.value for s in samples], units, percentile, resamples=resamples, seed=seed
    )
    limit = _limit(samples)
    low, high = _interval(replicates)
    return _estimate(low, limit), _estimate(high, limit)


# --- 짝 비교 ---------------------------------------------------------------------


def sign_flip_p_value(
    differences: list[float], units: list[Unit], *, resamples: int, seed: int
) -> float:
    """Two-sided signed-rank p-value. Without a real difference the two sides of
    a unit could be swapped, which flips its signs. Very slow calls have high
    ranks, so a combination that is usually faster but sometimes very slow may
    not pass; its interval alone would hide that."""
    codes = {unit: index for index, unit in enumerate(dict.fromkeys(units))}
    values = np.asarray(differences, dtype=float)
    sizes, inverse, counts = np.unique(
        np.abs(values), return_inverse=True, return_counts=True
    )
    # Equal sizes share the mean of their ranks.
    last = np.cumsum(counts)
    rank = (last - (counts - 1) / 2)[inverse]
    per_unit = np.zeros(len(codes))
    np.add.at(per_unit, [codes[u] for u in units], np.sign(values) * rank)
    signs = np.random.default_rng(seed).choice(
        (-1.0, 1.0), size=(resamples, len(codes))
    )
    extreme = int((np.abs(signs @ per_unit) >= abs(per_unit.sum()) - 1e-9).sum())
    return (extreme + 1) / (resamples + 1)


@dataclass(slots=True)
class Comparison:
    """``first`` compared with ``second``; a negative difference is faster."""

    first: Hashable
    second: Hashable
    verdict: str = UNDECIDABLE
    reason: str | None = None
    pairs: int = 0
    units: int = 0
    # Pairs in which one side timed out; their difference is an underestimate.
    timeout_pairs: int = 0
    # Pairs in which both sides timed out say nothing about the order.
    both_timeout_pairs: int = 0
    difference_ms: float | None = None
    interval_ms: tuple[float, float] | None = None
    p_value: float | None = None
    adjusted_p: float | None = None


def _paired(
    first: list[Sample], second: list[Sample]
) -> tuple[list[float], list[Unit], int, int]:
    others = {s.pair: s for s in second}
    differences, units = [], []
    one_sided = both = 0
    for sample in first:
        other = others.get(sample.pair)
        if other is None:
            continue
        if sample.censored and other.censored:
            both += 1
            continue
        one_sided += sample.censored or other.censored
        differences.append(sample.value - other.value)
        units.append(sample.unit)
    return differences, units, one_sided, both


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values in the given order."""
    count = len(p_values)
    adjusted = [0.0] * count
    running = 0.0
    for position, index in enumerate(sorted(range(count), key=p_values.__getitem__)):
        running = max(running, min(1.0, (count - position) * p_values[index]))
        adjusted[index] = running
    return adjusted


def compare_all(
    samples: Mapping[Hashable, list[Sample]],
    *,
    min_difference_ms: float,
    min_pairs: int,
    resamples: int,
    seed: int,
    blocked: Mapping[Hashable, str] | None = None,
) -> list[Comparison]:
    """Every pair of combinations, judged on the median paired difference.

    ``blocked`` names combinations that cannot be judged and why.
    """
    if min_difference_ms <= 0:
        raise ValueError("the smallest meaningful difference must be positive")
    if min_pairs < 1:
        raise ValueError("min_pairs must be at least 1")
    blocked = blocked or {}
    names = list(samples)
    comparisons = []
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            result = Comparison(first, second)
            comparisons.append(result)
            reason = blocked.get(first) or blocked.get(second)
            differences, units, one, both = _paired(samples[first], samples[second])
            result.pairs, result.units = len(differences), len(set(units))
            result.timeout_pairs, result.both_timeout_pairs = one, both
            if reason:
                result.reason = reason
            elif result.pairs < min_pairs:
                result.reason = f"짝이 모자람 ({result.pairs}개, 기준 {min_pairs}개)"
            elif result.units < MIN_UNITS:
                result.reason = (
                    f"(시간대, 사례) 단위가 모자람 ({result.units}개, "
                    f"기준 {MIN_UNITS}개)"
                )
            else:
                replicates = bootstrap(
                    differences, units, None, resamples=resamples, seed=seed
                )
                result.difference_ms = statistics.median(differences)
                result.interval_ms = _interval(replicates)
                result.p_value = sign_flip_p_value(
                    differences, units, resamples=resamples, seed=seed
                )
    judged = [c for c in comparisons if c.p_value is not None]
    if judged and len(judged) / (resamples + 1) >= 1 - CONFIDENCE:
        # Even the smallest possible p-value could not pass the correction.
        raise ValueError(
            f"{resamples} resamples are too few for {len(judged)} comparisons"
        )
    for comparison, value in zip(
        judged, holm([c.p_value for c in judged]), strict=True
    ):
        comparison.adjusted_p = value
        if len(judged) * 2 / 2**comparison.units >= 1 - CONFIDENCE:
            # Not even the clearest difference could pass with this few units.
            comparison.reason = (
                f"(시간대, 사례) 단위 {comparison.units}개로는 비교 {len(judged)}건의"
                " 보정을 통과할 수 없음"
            )
            continue
        low, high = comparison.interval_ms
        comparison.verdict = NOT_DISTINGUISHED
        if low <= 0 <= high:
            continue
        if value >= 1 - CONFIDENCE:
            comparison.reason = "짝마다 방향이 일정하지 않음"
        elif abs(comparison.difference_ms) < min_difference_ms:
            comparison.reason = "최소 의미 차이 미만"
        else:
            comparison.verdict = FASTER if comparison.difference_ms < 0 else SLOWER
    return comparisons


def ranks(
    names: list[Hashable], comparisons: list[Comparison]
) -> dict[Hashable, int | None]:
    """1 + the number of combinations judged faster, so combinations that are not
    distinguished from each other share a rank unless a third one separates them.

    None when a combination could not be compared with another one that could.
    """
    undecided: dict[Hashable, set[Hashable]] = {name: set() for name in names}
    faster: dict[Hashable, int] = dict.fromkeys(names, 0)
    for c in comparisons:
        if c.verdict == UNDECIDABLE:
            undecided[c.first].add(c.second)
            undecided[c.second].add(c.first)
        elif c.verdict == FASTER:
            faster[c.second] += 1
        elif c.verdict == SLOWER:
            faster[c.first] += 1
    alone = {name for name in names if len(undecided[name]) == len(names) - 1}
    return {
        name: None if name in alone or undecided[name] - alone else faster[name] + 1
        for name in names
    }
