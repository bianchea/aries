"""Branch-safe trace logarithms for accretive complex matrices."""

import numpy as np


def principal_eigenvalues(A):
    """Return eigenvalues without imposing a scalar-determinant branch."""

    matrix = np.asarray(A, dtype=np.complex128)
    return np.linalg.eigvals(matrix)


def principal_trace_log(A):
    """Evaluate ``Tr(Log(A))`` as a sum of individual principal logs.

    The final imaginary part is deliberately not wrapped back to ``(-pi, pi]``.
    """

    return np.sum(np.log(principal_eigenvalues(A)))


def principal_trace_log_from_sysv(factors, ipiv):
    """Accumulate ``Tr(Log(A))`` from LAPACK's lower ``ZSYSV`` factors.

    ``ZSYSV`` stores a pivoted complex-symmetric ``L D L.T`` factorization in
    the lower triangle.  The unit-triangular factor has determinant one and
    the symmetric pivot permutations contribute determinant one, so only the
    1x1 and 2x2 diagonal blocks of ``D`` contribute.  For accretive input,
    every Schur-complement pivot block is accretive; the principal scalar log
    of a 2x2 block determinant therefore equals the sum of the two principal
    eigenvalue logs, without wrapping the accumulated phase across blocks.

    This routine intentionally reads only the packed lower-triangle entries
    that belong to ``D``.  Entries below a 2x2 block may contain multipliers
    and are not part of that block.
    """

    factors = np.asarray(factors, dtype=np.complex128)
    ipiv = np.asarray(ipiv)
    if factors.ndim != 2 or factors.shape[0] != factors.shape[1]:
        raise ValueError("ZSYSV factors must be a square matrix")
    n = factors.shape[0]
    if ipiv.shape != (n,):
        raise ValueError("ZSYSV pivot array must have one entry per row")
    if not np.all(np.isfinite(factors)):
        raise ArithmeticError("ZSYSV returned nonfinite factor entries")

    trace_log = 0.0j
    k = 0
    while k < n:
        pivot = int(ipiv[k])
        if pivot > 0:
            value = factors[k, k]
            if value.real <= 0.0 or value == 0.0:
                raise ArithmeticError(
                    "ZSYSV 1x1 pivot left the accretive Gaussian domain"
                )
            trace_log += np.log(value)
            k += 1
            continue

        if k + 1 >= n or int(ipiv[k + 1]) != pivot:
            raise ArithmeticError("ZSYSV returned an invalid 2x2 pivot encoding")
        a = factors[k, k]
        c = factors[k + 1, k]
        d = factors[k + 1, k + 1]
        scale = max(abs(a), abs(c), abs(d))
        if not np.isfinite(scale) or scale == 0.0:
            raise ArithmeticError("ZSYSV produced a singular 2x2 pivot block")
        h00 = a.real / scale
        h01 = c.real / scale
        h11 = d.real / scale
        if h00 <= 0.0 or h11 <= 0.0 or h00 * h11 - h01 * h01 <= 0.0:
            raise ArithmeticError(
                "ZSYSV 2x2 pivot block left the accretive Gaussian domain"
            )
        # Scaling avoids overflow/underflow while retaining the complex-
        # symmetric determinant ad-c^2 (not the Hermitian ad-|c|^2).
        determinant_scaled = (a / scale) * (d / scale) - (c / scale) ** 2
        if determinant_scaled == 0.0 or not np.isfinite(determinant_scaled):
            raise ArithmeticError("ZSYSV produced a singular 2x2 pivot block")
        trace_log += 2.0 * np.log(scale) + np.log(determinant_scaled)
        k += 2

    if not np.isfinite(trace_log):
        raise ArithmeticError("ZSYSV pivot log produced a nonfinite trace log")
    return complex(trace_log)


__all__ = [
    "principal_eigenvalues",
    "principal_trace_log",
    "principal_trace_log_from_sysv",
]
