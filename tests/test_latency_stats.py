"""P5: 정답을 아는 합성 분포로 백분위, 구간, 짝 비교, 순위를 검사한다."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.model_comparison import latency_stats as ls
from app.model_comparison.latency_stats import Sample

OPTIONS = {"resamples": 2000, "seed": 0}


def samples(rng, *, scale=1500.0, blocks=3, cases=6, repeats=3, sigma=0.25):
    """로그정규 분포. 중간값은 scale이다."""
    return [
        Sample(
            float(scale * math.exp(rng.normal(0, sigma))),
            (block, case),
            (case, block * repeats + repeat),
        )
        for block in range(blocks)
        for case in range(cases)
        for repeat in range(repeats)
    ]


def plain(values, censored=()):
    found = [Sample(float(v), i, i) for i, v in enumerate(values)]
    return found + [
        Sample(float(v), 1000 + i, 1000 + i, True) for i, v in enumerate(censored)
    ]


def compare(a, b, *, difference=100.0, pairs=20, **kwargs):
    (result,) = ls.compare_all(
        {"a": a, "b": b}, min_difference_ms=difference, min_pairs=pairs,
        **OPTIONS, **kwargs,
    )
    return result


# --- 분포 ------------------------------------------------------------------------


def test_known_values():
    result = ls.describe(plain(range(1, 101)))
    assert result["p50"].value == 50.5
    assert result["p95"].value == 95 and result["p99"].value == 99
    assert result["mean"].value == 50.5
    assert result["stdev"] == pytest.approx(29.0115, abs=1e-3)
    assert result["iqr"] == 50
    assert result["p95_p50_ratio"] == pytest.approx(95 / 50.5)


@pytest.mark.parametrize(
    "count,p95,p99", [(19, False, False), (20, True, False), (99, True, False),
                      (100, True, True)],
)
def test_percentiles_need_enough_samples(count, p95, p99):
    result = ls.describe(plain(range(count)))
    assert (result["p95"] is not None) is p95
    assert (result["p99"] is not None) is p99


def test_empty_combination_has_no_values():
    assert {k: v for k, v in ls.describe([]).items() if v is not None} == {"n": 0}


def test_timeouts_turn_affected_statistics_into_lower_bounds():
    result = ls.describe(plain(range(1, 20), censored=[20000]))
    assert result["p50"] == ls.Estimate(10.5)
    assert result["p95"] == ls.Estimate(19)
    assert result["max"] == ls.Estimate(20000, at_least=True)
    assert result["mean"].at_least and result["stdev"] is None
    many = ls.describe(plain(range(1, 19), censored=[20000, 20000]))
    assert many["p95"] == ls.Estimate(20000, at_least=True)
    assert many["p95_p50_ratio"] is None


# --- 신뢰구간 ---------------------------------------------------------------------


def test_weighted_bootstrap_equals_resampling_rows_by_hand():
    rng = np.random.default_rng(1)
    found = samples(rng, blocks=2, cases=5, repeats=3)
    values = [s.value for s in found]
    units = [s.unit for s in found]
    order = list(dict.fromkeys(units))
    drawn = np.random.default_rng(5).integers(0, len(order), size=(50, len(order)))
    medians, p95 = [], []
    for picks in drawn:
        pool = [v for p in picks for v, u in zip(values, units) if u == order[p]]
        medians.append(float(np.median(pool)))
        p95.append(sorted(pool)[math.ceil(0.95 * len(pool)) - 1])
    options = {"resamples": 50, "seed": 5}
    assert ls.bootstrap(values, units, None, **options) == pytest.approx(medians)
    assert ls.bootstrap(values, units, 0.95, **options) == pytest.approx(p95)


def test_interval_covers_the_true_median_about_95_percent_of_the_time():
    rng = np.random.default_rng(2)
    hits = 0
    for _ in range(200):
        low, high = ls.confidence_interval(
            samples(rng), "p50", resamples=400, seed=0
        )
        hits += low.value <= 1500 <= high.value
    assert 0.88 <= hits / 200 <= 0.99


def test_interval_is_reproducible_and_missing_for_few_samples_or_units():
    found = samples(np.random.default_rng(3))
    first = ls.confidence_interval(found, "p95", **OPTIONS)
    assert first == ls.confidence_interval(found, "p95", **OPTIONS)
    assert ls.confidence_interval(found[:19], "p95", **OPTIONS) is None
    one_unit = [Sample(s.value, "same", s.pair) for s in found]
    assert ls.confidence_interval(one_unit, "p50", **OPTIONS) is None


def test_units_that_move_together_widen_the_interval():
    rng = np.random.default_rng(4)
    shared = {unit: rng.normal(0, 300) for unit in range(12)}
    grouped = [
        Sample(1500 + shared[u] + rng.normal(0, 20), u, (u, r))
        for u in range(12) for r in range(10)
    ]
    by_row = [Sample(s.value, i, s.pair) for i, s in enumerate(grouped)]

    def width(found):
        low, high = ls.confidence_interval(found, "p50", **OPTIONS)
        return high.value - low.value

    assert width(grouped) > 1.5 * width(by_row)


# --- 짝 비교 ---------------------------------------------------------------------


def test_same_distribution_is_not_distinguished():
    rng = np.random.default_rng(5)
    wrong = 0
    for _ in range(100):
        result = compare(samples(rng), samples(rng), difference=1e-6)
        wrong += result.verdict != ls.NOT_DISTINGUISHED
    assert wrong <= 10


def test_many_equal_combinations_are_not_distinguished_after_correction():
    rng = np.random.default_rng(6)
    wrong = 0
    for _ in range(40):
        found = {name: samples(rng) for name in "abcde"}
        wrong += any(
            c.verdict != ls.NOT_DISTINGUISHED
            for c in ls.compare_all(
                found, min_difference_ms=1e-6, min_pairs=20, **OPTIONS
            )
        )
    assert wrong <= 6


def test_clear_difference_has_a_direction():
    rng = np.random.default_rng(7)
    fast, slow = samples(rng), samples(rng, scale=2500)
    result = compare(fast, slow)
    assert result.verdict == ls.FASTER and result.pairs == 54 and result.units == 18
    low, high = result.interval_ms
    assert low < -1000 < high < 0
    assert compare(slow, fast).verdict == ls.SLOWER


def test_difference_below_the_meaningful_size_is_not_distinguished():
    rng = np.random.default_rng(8)
    found = samples(rng)
    slower = [Sample(s.value + 50, s.unit, s.pair) for s in found]
    result = compare(found, slower, difference=100)
    assert result.difference_ms == pytest.approx(-50)
    assert result.verdict == ls.NOT_DISTINGUISHED and "최소 의미 차이" in result.reason
    assert compare(found, slower, difference=40).verdict == ls.FASTER


def test_identical_values_are_tied():
    found = samples(np.random.default_rng(9))
    result = compare(found, found)
    assert result.difference_ms == 0 and result.p_value == 1
    assert result.verdict == ls.NOT_DISTINGUISHED


def test_too_few_pairs_units_or_unmet_conditions_are_undecidable():
    rng = np.random.default_rng(10)
    a, b = samples(rng), samples(rng, scale=5000)
    assert "짝이 모자람 (54개" in compare(a, b, pairs=55).reason
    few_units = {"blocks": 1, "cases": 9, "repeats": 6}
    few = compare(samples(rng, **few_units), samples(rng, scale=5000, **few_units))
    assert few.verdict == ls.UNDECIDABLE and "단위가 모자람" in few.reason
    blocked = compare(a, b, blocked={"b": "조건 불충족"})
    assert blocked.verdict == ls.UNDECIDABLE and blocked.reason == "조건 불충족"
    # 짝이 맞지 않는 표본은 비교에 쓰지 않는다.
    other = [Sample(s.value, s.unit, ("other", s.pair)) for s in b]
    assert compare(a, other).pairs == 0


def test_timeout_pairs_shrink_the_difference_and_double_timeouts_are_dropped():
    found = [Sample(1000.0, (0, i), i) for i in range(30)]
    slow = [
        Sample(20000.0 if i < 12 else 3000.0, (0, i), i, censored=i < 12)
        for i in range(30)
    ]
    result = compare(found, slow)
    assert result.verdict == ls.FASTER and result.timeout_pairs == 12
    both = [Sample(20000.0, s.unit, s.pair, s.pair < 5) for s in found]
    assert compare(both, slow).both_timeout_pairs == 5


def test_corrections_that_cannot_be_passed_are_reported():
    rng = np.random.default_rng(11)
    ten_units = {"blocks": 2, "cases": 5, "repeats": 3}
    found = {i: samples(rng, scale=1000 * (i + 1), **ten_units) for i in range(8)}
    results = ls.compare_all(found, min_difference_ms=1, min_pairs=20, **OPTIONS)
    assert {c.verdict for c in results} == {ls.UNDECIDABLE}
    assert "보정을 통과할 수 없음" in results[0].reason
    with pytest.raises(ValueError, match="too few"):
        ls.compare_all(found, min_difference_ms=1, min_pairs=20, resamples=99, seed=0)


def test_holm():
    assert ls.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert ls.holm([0.9, 0.8]) == [1.0, 1.0]


def test_meaningful_difference_has_no_default():
    with pytest.raises(TypeError):
        ls.compare_all({}, min_pairs=1, **OPTIONS)
    with pytest.raises(ValueError):
        ls.compare_all({}, min_difference_ms=0, min_pairs=1, **OPTIONS)


def test_ranks_share_places_and_skip_what_could_not_be_compared():
    def c(a, b, verdict):
        return ls.Comparison(a, b, verdict)

    tied = [c("a", "b", ls.NOT_DISTINGUISHED), c("a", "c", ls.FASTER),
            c("b", "c", ls.NOT_DISTINGUISHED)]
    assert ls.ranks(["a", "b", "c"], tied) == {"a": 1, "b": 1, "c": 2}
    lonely = [c("a", "b", ls.FASTER), c("a", "c", ls.UNDECIDABLE),
              c("b", "c", ls.UNDECIDABLE)]
    assert ls.ranks(["a", "b", "c"], lonely) == {"a": 1, "b": 2, "c": None}
    partly = [c("a", "b", ls.UNDECIDABLE), c("a", "c", ls.FASTER),
              c("b", "c", ls.FASTER)]
    assert ls.ranks(["a", "b", "c"], partly) == {"a": None, "b": None, "c": 3}
