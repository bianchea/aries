"""Validation and normalization for molecular coordinate maps.

Handles float32/float64 rounding artifacts in Duschinsky rotation matrices
by applying polar-decomposition orthonormalization when the defect is
consistent with the declared source precision.  Genuinely non-orthogonal,
square maps are retained when ``general_linear`` coordinates are requested.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

import numpy as np


class OrthogonalityDecision(str, Enum):
    ALREADY_ORTHOGONAL = "already_orthogonal"
    CORRECTED = "corrected"
    FAILED_NONORTHOGONAL = "failed_nonorthogonal"


@dataclass(frozen=True)
class CoordinateCorrectionDiagnostics:
    orthogonality_defect: float          # |J^T J - I|_F before correction
    correction_magnitude_frobenius: float  # |J_orth - J_original|_F
    correction_magnitude_max: float      # max_ij |J_orth - J_original|
    svd_singular_values: tuple[float, ...]  # S from J = U·S·Vh
    decision: OrthogonalityDecision
    message: str = ""


_PRECISION_LIMITS: dict[str, float] = {
    "float32": 5.0e-5,
    "float64": 1.0e-8,
    "unknown": 1.0e-6,
}
_GENERAL_LINEAR_CONDITION_LIMIT = 1.0e12


@dataclass(frozen=True)
class MolecularCoordinateMap:
    """Normalized Duschinsky rotation with provenance.

    For ``orthogonal_normal_modes``, the stored ``matrix`` is guaranteed to
    satisfy ``matrix.T @ matrix ≈ I`` to working precision.  The original
    input is preserved in ``original_matrix`` and every correction is
    recorded in ``correction_diagnostics``.
    """

    matrix: np.ndarray
    expected_structure: Literal["orthogonal_normal_modes", "general_linear"]
    source_precision: Literal["float32", "float64", "unknown"]
    original_matrix: np.ndarray | None
    correction_diagnostics: CoordinateCorrectionDiagnostics | None

    def __post_init__(self) -> None:
        raw_matrix = np.asarray(self.matrix)
        if np.max(np.abs(np.imag(raw_matrix))) > 1e-12:
            raise ValueError("molecular coordinate maps must be real")
        matrix = np.asarray(np.real(raw_matrix), dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("coordinate map must be a square matrix")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("coordinate map must contain only finite values")
        if np.linalg.matrix_rank(matrix) != matrix.shape[0]:
            raise ValueError("general linear coordinate map must be invertible")
        object.__setattr__(self, "matrix", matrix)
        if self.original_matrix is not None:
            object.__setattr__(self, "original_matrix",
                               np.asarray(self.original_matrix, dtype=complex))
        if self.correction_diagnostics is not None:
            diag = self.correction_diagnostics
            if diag.decision != OrthogonalityDecision.FAILED_NONORTHOGONAL:
                residual = np.max(np.abs(matrix.T @ matrix - np.eye(matrix.shape[0], dtype=float)))
                if residual > 1e-12:
                    raise ValueError(
                        "MolecularCoordinateMap with non-failed decision must "
                        f"be orthogonal; residual {residual:.2e}")

    @property
    def n_modes(self) -> int:
        return self.matrix.shape[0]

    @property
    def jacobian(self) -> float:
        """Absolute coordinate-volume Jacobian ``|det J|``."""

        return float(abs(np.linalg.det(self.matrix)))

    @property
    def condition_number(self) -> float:
        return float(np.linalg.cond(self.matrix))

    def provenance(self) -> dict[str, Any]:
        diag = self.correction_diagnostics
        if diag is None:
            return {
                "normalized": False,
                "structure": self.expected_structure,
                "jacobian": self.jacobian,
                "condition_number": self.condition_number,
            }
        return {
            "normalized": diag.decision == OrthogonalityDecision.CORRECTED,
            "decision": diag.decision.value,
            "original_defect": float(diag.orthogonality_defect),
            "correction_frobenius": float(diag.correction_magnitude_frobenius),
            "correction_max": float(diag.correction_magnitude_max),
        }


def normalize_orthogonal_coordinates(
    matrix: np.ndarray,
    expected_structure: Literal["orthogonal_normal_modes", "general_linear"] = "orthogonal_normal_modes",
    source_precision: Literal["float32", "float64", "unknown"] = "unknown",
) -> MolecularCoordinateMap:
    """Validate and optionally orthonormalize a Duschinsky rotation.

    For ``orthogonal_normal_modes``:
      1. Measure the orthogonality defect ``|J^T J - I|_F``.
      2. If the defect is within machine-epsilon tolerance (< 1e-12),
         return the matrix unchanged.
      3. Compute the nearest orthogonal matrix via polar decomposition
         ``J_orth = U @ Vh`` from ``SVD(J)``.
      4. Measure the correction magnitude ``|J_orth - J|``.
      5. Accept the correction only when it is consistent with
         *source_precision*.
      6. Record the decision and diagnostic data.

    For ``general_linear``:
      No orthonormalization is attempted.  The matrix is returned as-is.

    Returns
    -------
    MolecularCoordinateMap
        Always carries the original matrix and correction provenance.
    """

    J = np.asarray(matrix, dtype=complex)
    if J.ndim != 2 or J.shape[0] != J.shape[1]:
        raise ValueError("coordinate map must be a square matrix")

    n = J.shape[0]
    if expected_structure not in {"orthogonal_normal_modes", "general_linear"}:
        raise ValueError(
            "expected_structure must be 'orthogonal_normal_modes' or "
            "'general_linear'")

    # ---- general-linear: validate but do not alter the supplied map --------
    if expected_structure == "general_linear":
        imaginary = float(np.max(np.abs(np.imag(J))))
        if imaginary > 1e-12:
            raise ValueError(
                "general linear coordinate map must be real; "
                f"imaginary part max is {imaginary:.2e}")
        J_real = np.real(J)
        if not np.all(np.isfinite(J_real)):
            raise ValueError("general linear coordinate map must contain only finite values")
        if np.linalg.matrix_rank(J_real) != n:
            raise ValueError("general linear coordinate map must be invertible")
        condition = float(np.linalg.cond(J_real))
        if not np.isfinite(condition) or condition > _GENERAL_LINEAR_CONDITION_LIMIT:
            raise ValueError(
                "general linear coordinate map is numerically ill-conditioned; "
                f"condition number {condition:.2e} exceeds "
                f"{_GENERAL_LINEAR_CONDITION_LIMIT:.2e}")
        return MolecularCoordinateMap(
            matrix=J_real, expected_structure=expected_structure,
            source_precision=source_precision, original_matrix=J.copy(),
            correction_diagnostics=None)

    # ---- imaginary part check: must be real before any processing ----------
    defect_real = np.max(np.abs(np.imag(J)))
    if defect_real > 1e-12:
        raise ValueError(
            f"Duschinsky matrix rejected: imaginary part max {defect_real:.2e} > 1e-12; "
            f"matrix must be real orthogonal")

    J_real = np.real(J).copy()
    JTJ = J_real.T @ J_real
    identity = np.eye(n)
    defect = float(np.linalg.norm(JTJ - identity, ord="fro"))

    # Already orthogonal to within fp noise → pass through
    if defect < 1e-12:
        return MolecularCoordinateMap(
            matrix=J_real, expected_structure=expected_structure,
            source_precision=source_precision, original_matrix=matrix.copy(),
            correction_diagnostics=CoordinateCorrectionDiagnostics(
                orthogonality_defect=defect, correction_magnitude_frobenius=0.0,
                correction_magnitude_max=0.0, svd_singular_values=(),
                decision=OrthogonalityDecision.ALREADY_ORTHOGONAL,
                message="matrix already orthogonal to fp tolerance"))

    # ---- polar decomposition ----------------------------------------------
    U, S, Vh = np.linalg.svd(J_real, full_matrices=False)
    J_orth = U @ Vh
    correction = J_orth - J_real
    correction_fro = float(np.linalg.norm(correction, ord="fro"))
    correction_max = float(np.max(np.abs(correction)))
    singular_values = tuple(float(s) for s in S)

    # ---- acceptance gating ------------------------------------------------
    limit = _PRECISION_LIMITS.get(source_precision, _PRECISION_LIMITS["unknown"])
    material_defect = defect > 0.01

    if material_defect:
        diag = CoordinateCorrectionDiagnostics(
            orthogonality_defect=defect,
            correction_magnitude_frobenius=correction_fro,
            correction_magnitude_max=correction_max,
            svd_singular_values=singular_values,
            decision=OrthogonalityDecision.FAILED_NONORTHOGONAL,
            message=f"orthogonality defect {defect:.2e} > 0.01; matrix is materially nonorthogonal")
        raise ValueError(f"Duschinsky matrix rejected: {diag.message}")

    if correction_max > limit:
        diag = CoordinateCorrectionDiagnostics(
            orthogonality_defect=defect,
            correction_magnitude_frobenius=correction_fro,
            correction_magnitude_max=correction_max,
            svd_singular_values=singular_values,
            decision=OrthogonalityDecision.FAILED_NONORTHOGONAL,
            message=f"correction max {correction_max:.2e} exceeds precision limit {limit:.2e}; "
                     f"matrix may be genuinely nonorthogonal rather than a rounding artifact")
        raise ValueError(f"Duschinsky matrix rejected: {diag.message}")

    # ---- accepted correction -----------------------------------------------
    diag = CoordinateCorrectionDiagnostics(
        orthogonality_defect=defect,
        correction_magnitude_frobenius=correction_fro,
        correction_magnitude_max=correction_max,
        svd_singular_values=singular_values,
        decision=OrthogonalityDecision.CORRECTED,
        message=f"orthonormalized via polar decomposition; "
                 f"defect {defect:.2e}, correction fro {correction_fro:.2e}, "
                 f"max {correction_max:.2e}")

    return MolecularCoordinateMap(
        matrix=J_orth, expected_structure=expected_structure,
        source_precision=source_precision,
        original_matrix=matrix.copy() if correction_max > 0 else J_real.copy(),
        correction_diagnostics=diag)
