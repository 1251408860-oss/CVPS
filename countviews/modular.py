"""Necessary integer-feasibility tests for a grouped count model."""

import math

import numpy as np


def _signed_rows(model, score_bounds):
    matrix = model.matrix.tocsr()
    if not matrix.has_canonical_format:
        matrix = matrix.copy()
        matrix.sum_duplicates()
    rows = []
    for i, (lo, hi) in enumerate(zip(model.lower, model.upper, strict=True)):
        start, stop = matrix.indptr[i : i + 2]
        indices = matrix.indices[start:stop]
        values = matrix.data[start:stop]
        if np.any((values != 0) & (abs(values) != 1)):
            raise ValueError("count rows must have coefficients in {-1, 0, 1}")
        lower = math.ceil(lo) if np.isfinite(lo) else None
        upper = math.floor(hi) if np.isfinite(hi) else None
        rows.append((indices[values == 1], indices[values == -1], lower, upper))
    if score_bounds is not None:
        # The model minimizes q - p. The queried advantage is p - q.
        objective = np.asarray(model.objective)
        if np.any((objective != 0) & (abs(objective) != 1)):
            raise ValueError("the advantage must have unit coefficients")
        positive = np.flatnonzero(objective == -1)
        negative = np.flatnonzero(objective == 1)
        rows.append((positive, negative, *score_bounds))
    return rows


def _tighten_boxes(rows, lower, upper):
    """Propagate each signed sum's minimum and maximum to its variables."""
    while True:
        old_lower, old_upper = lower.copy(), upper.copy()
        for positive, negative, lo, hi in rows:
            lp, ln = lower[positive], lower[negative]
            up, un = upper[positive], upper[negative]
            least = int(lp.sum() - un.sum())
            most = int(up.sum() - ln.sum())
            if lo is not None and (lo > most or (hi is not None and lo > hi)):
                return None
            if hi is not None and hi < least:
                return None
            if lo is not None and lo > least:
                lower[positive] = np.maximum(lp, lo - most + up)
                upper[negative] = np.minimum(un, most - lo + ln)
            if hi is not None and hi < most:
                upper[positive] = np.minimum(up, hi - least + lp)
                lower[negative] = np.maximum(ln, least - hi + un)
        if np.any(lower > upper):
            return None
        if np.array_equal(old_lower, lower) and np.array_equal(old_upper, upper):
            return lower, upper


def _consistent_modulo(equations, prime):
    basis = {}
    for indices, signs, target in equations:
        row = {
            int(i): int(value) % prime for i, value in zip(indices, signs, strict=True)
        }
        rhs = target % prime
        while row:
            pivot = min(row)
            factor = row[pivot]
            if pivot not in basis:
                inverse = pow(factor, -1, prime)
                basis[pivot] = (
                    {i: v * inverse % prime for i, v in row.items()},
                    rhs * inverse % prime,
                )
                break
            other, other_rhs = basis[pivot]
            for i, coefficient in other.items():
                reduced = (row.get(i, 0) - factor * coefficient) % prime
                if reduced:
                    row[i] = reduced
                else:
                    row.pop(i, None)
            rhs = (rhs - factor * other_rhs) % prime
        else:
            if rhs:
                return False
    return True


def possible_over_small_primes(model, bounds):
    """Check a closed residual-advantage interval, or just the model if bounds is None.

    The model supplies a sparse matrix, signed row bounds, the minimization
    objective q - p and integer variable capacities in box_upper. Variable lower
    bounds default to zero. A rejection comes with its reason. A surviving
    system still needs an integer witness or an exact solver.
    """
    rows = _signed_rows(model, bounds)
    upper = np.asarray(model.box_upper, dtype=np.int64).copy()
    lower = np.asarray(
        getattr(model, "box", np.zeros_like(upper)), dtype=np.int64
    ).copy()
    boxes = _tighten_boxes(rows, lower, upper)
    if boxes is None:
        return False, "integer bounds"
    lower, upper = boxes
    free = lower < upper
    equations = []
    for positive, negative, lo, hi in rows:
        if lo is None or lo != hi:
            continue
        p_free, n_free = free[positive], free[negative]
        indices = np.concatenate((positive[p_free], negative[n_free]))
        signs = np.concatenate(
            (np.ones(p_free.sum(), dtype=int), -np.ones(n_free.sum(), dtype=int))
        )
        fixed = int(lower[positive[~p_free]].sum() - lower[negative[~n_free]].sum())
        equations.append((indices, signs, lo - fixed))
    for prime in (2, 3, 5, 7):
        if not _consistent_modulo(equations, prime):
            return False, str(prime)
    return True, None
