"""Exact longest-zero-run p-value (frozen 5.4) versus brute-force enumeration and Monte Carlo."""
import itertools
import math

import numpy as np

from src.analysis.product_patterns import longest_runs, n_arrangements_below, p_longest_run


def longest(seq):
    best = run = 0
    for v in seq:
        run = run + 1 if v == 0 else 0
        best = max(best, run)
    return best


def test_exact_equals_enumeration_small_n():
    for n in range(1, 17):
        for n0 in range(0, n + 1):
            n1 = n - n0
            counts = {}
            for pos in itertools.combinations(range(n), n0):
                s = [1] * n
                for i in pos:
                    s[i] = 0
                L = longest(s)
                counts[L] = counts.get(L, 0) + 1
            total = math.comb(n, n0)
            for L in range(1, n0 + 1):
                below = sum(c for k, c in counts.items() if k < L)
                assert n_arrangements_below(n0, n1, L) == below
                p_enum = sum(c for k, c in counts.items() if k >= L) / total
                assert abs(p_longest_run(n0, n1, L) - p_enum) < 1e-12


def test_monte_carlo_agreement():
    rng = np.random.default_rng(42)
    for n0, n1, L in [(80, 31, 9), (60, 51, 5), (95, 16, 20), (40, 71, 3)]:
        x = np.array([0] * n0 + [1] * n1)
        sims = np.array([longest(rng.permutation(x)) >= L for _ in range(10000)])
        p = p_longest_run(n0, n1, L)
        se = math.sqrt(p * (1 - p) / 10000) + 1e-9
        assert abs(sims.mean() - p) < 4 * se + 1e-3


def test_longest_runs_vectorised():
    rng = np.random.default_rng(1)
    m = rng.random((200, 111)) < 0.7
    L, end, nmax = longest_runs(m)
    for r in range(200):
        seq = [0 if v else 1 for v in m[r]]                       # True = zero week
        assert L[r] == longest(seq)
        if L[r] > 0:
            start = end[r] - L[r] + 1
            assert m[r, start:end[r] + 1].all()
            assert all(not m[r, s:s + L[r]].all() for s in range(0, start))   # earliest maximal run
            starts = [s for s in range(111 - L[r] + 1) if m[r, s:s + L[r]].all()
                      and (s == 0 or not m[r, s - 1]) and (s + L[r] == 111 or not m[r, s + L[r]])]
            assert nmax[r] == len(starts)


def test_p_is_one_for_zero_length_and_monotone():
    assert p_longest_run(10, 5, 0) == 1.0
    ps = [p_longest_run(50, 61, L) for L in range(1, 51)]
    assert all(a >= b for a, b in zip(ps, ps[1:]))
