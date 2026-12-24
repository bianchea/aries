"""Harmonic surfaces and Gaussian factors in molecular coordinates."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Tuple
import numpy as np
from ..molecular_coordinates import normalize_orthogonal_coordinates


@lru_cache(maxsize=256)
def _integer_variables(variables):
    """Bounded reuse of immutable factor coordinate layouts, never time data."""
    return tuple(int(index) for index in variables)


@dataclass(frozen=True)
class GaussianFactor:
    """Local Gaussian factor embedded by global variable indices."""

    variables: Tuple[int, ...]
    A: Any
    b: Any
    c: complex = 0.0 + 0.0j
    # Harmonic propagators expose their squared Mehler normalization
    # separately so it can be combined with the global Gaussian
    # determinant before a single square root is selected.  Boundary and
    # user-supplied factors retain the multiplicative identity.
    mehler_normalization_squared: complex = 1.0 + 0.0j
    mehler_log_normalization: complex = 0.0 + 0.0j
    mehler_log_squared_continuous: complex = 0.0 + 0.0j
    mehler_caustic_count: int = 0
    mehler_min_abs_sin: float = 1.0
    mehler_min_caustic_distance: float = float("inf")
    mehler_nearest_caustic_index: int = 0
    mehler_reciprocal_magnitude: Any = None
    mehler_phase_mod8: int = 0

    def __post_init__(self):
        raw_variables = tuple(self.variables)
        try:
            variables = _integer_variables(raw_variables)
        except TypeError:
            # Preserve providers accepting int-convertible unhashable entries.
            variables = tuple(int(index) for index in raw_variables)
        from .block_chain import ModeDiagonalMatrix
        A = self.A if isinstance(self.A, ModeDiagonalMatrix) else np.asarray(self.A, dtype=complex)
        b = np.asarray(self.b, dtype=complex).reshape(-1)
        if A.shape != (len(variables), len(variables)):
            raise ValueError("GaussianFactor A shape does not match variables")
        if b.shape != (len(variables),):
            raise ValueError("GaussianFactor b shape does not match variables")
        object.__setattr__(self, "variables", variables)
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "c", complex(self.c))
        object.__setattr__(
            self, "mehler_normalization_squared",
            complex(self.mehler_normalization_squared))
        object.__setattr__(
            self, "mehler_log_normalization",
            complex(self.mehler_log_normalization))
        object.__setattr__(
            self, "mehler_log_squared_continuous",
            complex(self.mehler_log_squared_continuous))
        object.__setattr__(
            self, "mehler_caustic_count", int(self.mehler_caustic_count))
        object.__setattr__(
            self, "mehler_min_abs_sin", float(self.mehler_min_abs_sin))
        object.__setattr__(
            self, "mehler_min_caustic_distance",
            float(self.mehler_min_caustic_distance))
        object.__setattr__(
            self, "mehler_nearest_caustic_index",
            int(self.mehler_nearest_caustic_index))
        reciprocal = self.mehler_reciprocal_magnitude
        if reciprocal is not None:
            reciprocal = np.asarray(reciprocal, dtype=float).reshape(-1)
            if not np.all(np.isfinite(reciprocal) & (reciprocal > 0.0)):
                raise ValueError("Mehler coordinate scales must be finite and positive")
            reciprocal.setflags(write=False)
        object.__setattr__(self, "mehler_reciprocal_magnitude", reciprocal)
        object.__setattr__(self, "mehler_phase_mod8", int(self.mehler_phase_mod8) % 8)

    @classmethod
    def from_affine(cls, variables, J, K, A_y, b_y, c_y=0.0 + 0.0j):
        """Transform a local factor in y coordinates with y = J x + K."""

        J = np.asarray(J, dtype=complex)
        K = np.asarray(K, dtype=complex).reshape(-1)
        A_y = np.asarray(A_y, dtype=complex)
        b_y = np.asarray(b_y, dtype=complex).reshape(-1)
        A_x = J.T @ A_y @ J
        b_x = J.T @ (b_y - A_y @ K)
        c_x = complex(c_y) + b_y @ K - 0.5 * (K @ A_y @ K)
        return cls(tuple(variables), A_x, b_x, c_x)


@dataclass(frozen=True)
class GaussianBlock:
    """Local Gaussian block with variables described by node order."""

    nodes: Tuple[str, ...]
    A: Any
    b: Any
    c: Any = 0.0 + 0.0j

    def __post_init__(self):
        object.__setattr__(self, "nodes", tuple(str(node) for node in self.nodes))


@dataclass(frozen=True)
class DiagonalHarmonicSurface:
    """Minimal mass-weighted diagonal harmonic surface description."""

    frequencies: Any
    displacement: Any = 0.0
    energy: complex = 0.0 + 0.0j

    def arrays(self, n_modes):
        frequencies = np.asarray(self.frequencies, dtype=complex).reshape(-1)
        if frequencies.shape != (n_modes,):
            raise ValueError("surface frequencies must have one value per mode")
        displacement = np.asarray(self.displacement, dtype=complex)
        if displacement.ndim == 0:
            displacement = np.full(n_modes, displacement, dtype=complex)
        displacement = displacement.reshape(-1)
        if displacement.shape != (n_modes,):
            raise ValueError("surface displacement must be scalar or one value per mode")
        return frequencies, displacement, complex(self.energy)


@dataclass(frozen=True)
class DenseHarmonicSurface:
    """Mass-weighted harmonic surface described by the frequency matrix."""

    omega_matrix: Any
    displacement: Any = 0.0
    energy: complex = 0.0 + 0.0j

    def arrays(self, n_modes):
        omega_matrix = np.asarray(self.omega_matrix, dtype=complex)
        if omega_matrix.shape != (n_modes, n_modes):
            raise ValueError("omega_matrix must have shape (n_modes, n_modes)")
        displacement = np.asarray(self.displacement, dtype=complex)
        if displacement.ndim == 0:
            displacement = np.full(n_modes, displacement, dtype=complex)
        displacement = displacement.reshape(-1)
        if displacement.shape != (n_modes,):
            raise ValueError("surface displacement must be scalar or one value per mode")
        return omega_matrix, displacement, complex(self.energy)


@dataclass(frozen=True)
class DuschinskyHarmonicSurface:
    """Harmonic surface defined by frequencies plus a Duschinsky map.

    The displacement is stored in the surface's normal-coordinate basis, with
    the coordinate convention ``q_surface = J q_reference - displacement``.
    """

    frequencies: Any
    duschinsky: Any
    displacement: Any = 0.0
    reference: str | None = None
    energy: complex = 0.0 + 0.0j
    coordinate_structure: str = "auto"
    source_precision: str = "unknown"

    def __post_init__(self):
        if not self.reference:
            raise ValueError("Duschinsky surface requires an explicit coordinate reference")

    def arrays(self, n_modes):
        frequencies = np.asarray(self.frequencies, dtype=complex).reshape(-1)
        if frequencies.shape != (n_modes,):
            raise ValueError("surface frequencies must have one value per mode")
        if isinstance(self.duschinsky, str) and self.duschinsky.strip().lower() == "identity":
            duschinsky = np.eye(n_modes, dtype=complex)
        else:
            duschinsky = np.asarray(self.duschinsky, dtype=complex)
        if duschinsky.shape != (n_modes, n_modes):
            raise ValueError("surface duschinsky matrix must have shape (n_modes, n_modes)")
        structure = str(self.coordinate_structure).strip().lower()
        if structure not in {"auto", "orthogonal_normal_modes", "general_linear"}:
            raise ValueError(
                "coordinate_structure must be 'auto', "
                "'orthogonal_normal_modes', or 'general_linear'")
        if structure == "auto":
            # Preserve correction of rounded rotations, while retaining a
            # genuinely non-orthogonal, invertible coordinate map unchanged.
            try:
                coord_map = normalize_orthogonal_coordinates(
                    duschinsky, "orthogonal_normal_modes", self.source_precision)
            except ValueError:
                coord_map = normalize_orthogonal_coordinates(
                    duschinsky, "general_linear", self.source_precision)
        else:
            coord_map = normalize_orthogonal_coordinates(
                duschinsky, structure, self.source_precision)
        duschinsky = coord_map.matrix
        displacement = np.asarray(self.displacement, dtype=complex)
        if displacement.ndim == 0:
            displacement = np.full(n_modes, displacement, dtype=complex)
        displacement = displacement.reshape(-1)
        if displacement.shape != (n_modes,):
            raise ValueError("surface displacement must be scalar or one value per mode")
        return frequencies, duschinsky, displacement, str(self.reference), complex(self.energy)

    def dense_arrays(self, n_modes):
        """Return the reference-coordinate ground-state precision data.

        For an orthogonal map this is also the historical dense frequency
        representation.  For a general linear map propagation must retain the
        associated kinetic metric; :meth:`propagation_arrays` supplies the
        native oscillator plus the exact coordinate transform for that case.
        """

        frequencies, duschinsky, displacement, _reference, energy = self.arrays(n_modes)
        omega_matrix = duschinsky.T @ np.diag(frequencies) @ duschinsky
        reference_displacement = np.linalg.solve(duschinsky, displacement)
        return omega_matrix, reference_displacement, energy

    def propagation_arrays(self, n_modes):
        """Return native oscillator data for canonical affine propagation.

        ``q_surface = J q_reference - K`` and
        ``p_surface = J**(-T) p_reference``.  The final value is the coordinate
        kernel Jacobian ``|det J|``.
        """

        frequencies, J, K, _reference, energy = self.arrays(n_modes)
        return (np.diag(frequencies), K, energy, J,
                float(abs(np.linalg.det(J))))

    def is_orthogonal(self, n_modes, tolerance=1.0e-12):
        _frequencies, J, _K, _reference, _energy = self.arrays(n_modes)
        return bool(np.max(np.abs(J.T @ J - np.eye(n_modes))) <= tolerance)

    def hamiltonian_arrays(self, n_modes):
        """Return ``(G, F, h, c)`` in the reference coordinates.

        The Hamiltonian is ``p.T G p/2 + q.T F q/2 + h.T q + c``.
        This makes the non-identity kinetic metric induced by a general ``J``
        explicit without requiring it as an additional user input.
        """

        frequencies, J, K, _reference, energy = self.arrays(n_modes)
        inverse = np.linalg.inv(J)
        omega_squared = np.diag(frequencies ** 2)
        kinetic_metric = inverse @ inverse.T
        force_matrix = J.T @ omega_squared @ J
        linear = -(J.T @ omega_squared @ K)
        constant = complex(energy + 0.5 * (K @ omega_squared @ K))
        return kinetic_metric, force_matrix, linear, constant
