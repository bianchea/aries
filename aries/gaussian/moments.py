"""Gaussian assembly, operator products and normalized moments."""

from dataclasses import dataclass
from typing import Mapping, Tuple
import numpy as np
from .graph import (
    CoefficientFactor,
    CoordinateFactor,
    LocalExpansionTerm,
)


class GaussianAssembler:
    """Dense global Gaussian assembler."""

    def __init__(self, nodes, n_modes):
        self.nodes = tuple(nodes)
        self.n_modes = int(n_modes)
        self.dimension = len(self.nodes) * self.n_modes

    def assemble(self, factors):
        A = np.zeros((self.dimension, self.dimension), dtype=complex)
        b = np.zeros(self.dimension, dtype=complex)
        c = 0.0 + 0.0j
        for factor in factors:
            variables = tuple(factor.variables)
            if any(index < 0 or index >= self.dimension for index in variables):
                raise ValueError("GaussianFactor variable index outside global dimension")
            A[np.ix_(variables, variables)] += factor.A
            b[list(variables)] += factor.b
            c += factor.c
        return A, b, c


@dataclass(frozen=True)
class AlgebraTerm:
    coefficient_factors: Tuple[CoefficientFactor, ...]
    coordinate_factors: Tuple[CoordinateFactor, ...]
    output_indices: Tuple[str, ...]
    approximation_order: Mapping[str, int]
    output_id: str
    scale: complex = 1.0 + 0.0j

    def __post_init__(self):
        object.__setattr__(self, "coefficient_factors", tuple(self.coefficient_factors))
        object.__setattr__(self, "coordinate_factors", tuple(self.coordinate_factors))
        object.__setattr__(self, "output_indices", tuple(self.output_indices))
        labels = {str(key): int(value) for key, value in dict(self.approximation_order).items()}
        object.__setattr__(self, "approximation_order", labels)
        object.__setattr__(self, "output_id", str(self.output_id))
        object.__setattr__(self, "scale", complex(self.scale))


def _constant_expansion_term():
    return LocalExpansionTerm((), (), {})


def _merge_orders(left, right):
    result = dict(left)
    for key, value in dict(right).items():
        result[key] = result.get(key, 0) + int(value)
    return result


class InsertionProductBuilder:
    """Multiply local insertion expansions before requesting moments."""

    def __init__(self, approximation):
        self.approximation = approximation

    def build(self, expansion_groups, output):
        terms = [AlgebraTerm((), (), output.indices, {}, output.output_id)]
        for group in expansion_groups:
            group = tuple(group) or (_constant_expansion_term(),)
            new_terms = []
            for base in terms:
                for local in group:
                    orders = _merge_orders(base.approximation_order, local.order_labels)
                    if not self.approximation.allows(orders):
                        continue
                    new_terms.append(
                        AlgebraTerm(
                            base.coefficient_factors + local.coefficient_factors,
                            base.coordinate_factors + local.coordinate_factors,
                            output.indices,
                            orders,
                            output.output_id,
                            base.scale * local.scale,
                        )
                    )
            terms = new_terms
        return tuple(terms)


@dataclass(frozen=True)
class MomentFamily:
    """Canonical symbolic Gaussian moment request."""

    coordinate_factors: Tuple[CoordinateFactor, ...]
    axes: Tuple[str, ...]

    @classmethod
    def from_coordinates(cls, coordinate_factors):
        powers = {}
        for factor in coordinate_factors:
            key = (factor.branch, factor.node, factor.slot, factor.coordinate_map)
            powers[key] = powers.get(key, 0) + factor.power
        canonical = tuple(
            CoordinateFactor(node, slot, power, branch, coordinate_map)
            for (branch, node, slot, coordinate_map), power in sorted(
                powers.items(), key=lambda item: (str(item[0][0]), item[0][2], item[0][1])
            )
        )
        axes = []
        for factor in canonical:
            if factor.slot not in axes:
                axes.append(factor.slot)
        return cls(canonical, tuple(axes))


class MomentRegistry:
    """Deduplicate moment families required by algebra terms."""

    def __init__(self, algebra_terms):
        families = []
        family_to_id = {}
        term_moment_ids = []
        for term in algebra_terms:
            family = MomentFamily.from_coordinates(term.coordinate_factors)
            if family not in family_to_id:
                family_to_id[family] = len(families)
                families.append(family)
            term_moment_ids.append(family_to_id[family])
        self.families = tuple(families)
        self.term_moment_ids = tuple(term_moment_ids)


def _dense_gaussian_logdet(matrix, determinant=None):
    """Use pivoted LU for numerical stability and eigenvalue phases for the Gaussian branch.

    At short times a Mehler matrix can have widely separated eigenvalue
    scales. Summing their logarithms directly loses precision. The sum of
    principal angles is only needed to recover the integer winding of the
    LU phase before taking the inverse square root.
    """
    sign, log_abs = np.linalg.slogdet(matrix) if determinant is None else determinant
    if np.any(sign == 0):
        raise np.linalg.LinAlgError("singular Gaussian matrix")
    phase = np.angle(sign)
    branch = np.angle(np.linalg.eigvals(matrix)).sum(axis=-1)
    turns = np.rint((branch - phase) / (2 * np.pi))
    return log_abs + 1j * (phase + 2 * np.pi * turns)


class MomentEvaluator:
    """Dense Gaussian moment evaluator using Wick/Isserlis recursion."""

    def __init__(self, nodes, n_modes):
        self.nodes = tuple(nodes)
        self.n_modes = int(n_modes)
        self._node_offsets = {
            node: index * self.n_modes for index, node in enumerate(self.nodes)
        }

    @staticmethod
    def _moment_for_indices(mean, covariance, indices, cache):
        key = tuple(sorted(indices))
        if key in cache:
            return cache[key]
        if not key:
            return 1.0 + 0.0j
        first = key[0]
        rest = key[1:]
        value = mean[first] * MomentEvaluator._moment_for_indices(
            mean,
            covariance,
            rest,
            cache,
        )
        for position, partner in enumerate(rest):
            remaining = rest[:position] + rest[position + 1 :]
            value += covariance[first, partner] * MomentEvaluator._moment_for_indices(
                mean,
                covariance,
                remaining,
                cache,
            )
        cache[key] = value
        return value

    @staticmethod
    def _mean_covariance(A, b, return_covariance=True):
        dimension = A.shape[0]
        identity = np.eye(dimension, dtype=complex)
        if return_covariance:
            covariance = np.linalg.solve(A, identity)
            mean = covariance @ b
        else:
            covariance = None
            mean = np.linalg.solve(A, b)
        return mean, covariance

    @staticmethod
    def _normal_form(A, b, c, return_covariance=True):
        dimension = A.shape[0]
        mean, covariance = MomentEvaluator._mean_covariance(A, b, return_covariance)
        logdet = _dense_gaussian_logdet(A)
        logZ = (
            complex(c)
            + 0.5 * (b @ mean)
            + 0.5 * dimension * np.log(2.0 * np.pi)
            - 0.5 * logdet
        )
        return mean, covariance, np.exp(logZ)

    @staticmethod
    def _combined_mehler_normal_form(
            A, b, c, factors, return_covariance=True,
            root_route="continuous", collect_metadata=True):
        """Contract with one square root of the combined determinant.

        ``A``, ``b`` and ``c`` are the same assembled objects used by
        :meth:`_normal_form`.  The Mehler log already present in ``c`` is
        subtracted only while forming the unchanged non-normalization
        exponent; its analytically squared value is combined with det(A).
        """
        dimension = A.shape[0]
        mean, covariance = MomentEvaluator._mean_covariance(
            A, b, return_covariance)
        sign = None
        logabsdet = None
        if collect_metadata:
            sign, logabsdet = np.linalg.slogdet(A)
            if sign == 0:
                raise np.linalg.LinAlgError(
                    "singular combined Gaussian matrix")
        mehler_log = sum(
            (factor.mehler_log_normalization for factor in factors),
            0.0 + 0.0j)
        mehler_log_squared_continuous = sum(
            (factor.mehler_log_squared_continuous for factor in factors),
            0.0 + 0.0j)
        determinant_log = _dense_gaussian_logdet(
            A, (sign, logabsdet) if collect_metadata else None)
        # The continuous logarithm of N_M^2 is fixed analytically by the
        # propagation orientation and each mode's floor(omega*tau/pi).
        # It is independent of evaluation order and takes one square root
        # only after combination with the global determinant.
        continuous_root = np.exp(0.5*(
            dimension*np.log(2.0*np.pi)
            + mehler_log_squared_continuous
            - determinant_log))
        mehler_squared = None
        combined_squared = None
        principal_root = None
        if root_route == "principal" or collect_metadata:
            # This diagnostic route intentionally selects the principal root.
            # Form its historical product only when requested: that product
            # can overflow for large systems even when the continuous,
            # production normalization above is finite.
            mehler_squared = complex(np.prod([
                factor.mehler_normalization_squared for factor in factors]))
            if mehler_squared == 0 or not (
                    np.isfinite(mehler_squared.real)
                    and np.isfinite(mehler_squared.imag)):
                raise FloatingPointError(
                    "combined squared Mehler normalization is nonfinite")
            log_c2 = (dimension*np.log(2.0*np.pi)
                      + np.log(mehler_squared) - determinant_log)
            combined_squared = np.exp(log_c2)
            principal_root = np.sqrt(combined_squared)
        if root_route == "principal":
            combined_root = principal_root
        elif root_route == "continuous":
            combined_root = continuous_root
        else:
            raise ValueError("root_route must be principal or continuous")
        # c itself is untouched.  Remove only the explicitly identified
        # Mehler normalization that is now represented in combined_root.
        q = complex(c) - mehler_log + 0.5*(b @ mean)
        normalization = combined_root*np.exp(q)
        if not collect_metadata:
            return mean, covariance, normalization, {}
        caustic_count = sum(
            factor.mehler_caustic_count for factor in factors)
        harmonic_factors = [
            factor for factor in factors
            if factor.mehler_log_normalization != 0.0 + 0.0j]
        minimum_abs_sin = min(
            (factor.mehler_min_abs_sin for factor in harmonic_factors),
            default=1.0)
        minimum_caustic_distance = min(
            (factor.mehler_min_caustic_distance
             for factor in harmonic_factors), default=float("inf"))
        nearest_factor = min(
            harmonic_factors,
            key=lambda factor: factor.mehler_min_caustic_distance,
            default=None)
        condition_estimate = float(np.linalg.cond(A))
        quality_class = ("NEAR_CAUSTIC"
            if minimum_caustic_distance < 1.0e-6
            or condition_estimate > 1.0e8 else "REGULAR")
        metadata = {
            "determinant": complex(sign)*np.exp(logabsdet),
            "logabsdet": float(logabsdet),
            "determinant_phase": float(np.angle(sign)),
            "matrix_dimension": int(dimension),
            "condition_estimate": condition_estimate,
            "mehler_normalization_squared": mehler_squared,
            "mehler_log_normalization": mehler_log,
            "mehler_log_squared_continuous":
                mehler_log_squared_continuous,
            "caustic_count": int(caustic_count),
            "minimum_abs_sin": float(minimum_abs_sin),
            "minimum_caustic_distance":
                float(minimum_caustic_distance),
            "nearest_caustic_index": (
                nearest_factor.mehler_nearest_caustic_index
                if nearest_factor is not None else None),
            "quality_class": quality_class,
            "quality_policy": (
                "NEAR_CAUSTIC iff distance<1e-6 or cond(A)>1e8"),
            "combined_squared": combined_squared,
            "principal_root": principal_root,
            "continuous_root": continuous_root,
            "q": q,
        }
        return mean, covariance, normalization, metadata

    def evaluate(self, A, b, c, families, return_normalization=False):
        mean, covariance, normalization = self._normal_form(A, b, c, return_covariance=True)
        cache = {(): 1.0 + 0.0j}
        values = {
            family_id: self._evaluate_family(
                family,
                mean,
                covariance,
                normalization,
                cache,
            )
            for family_id, family in enumerate(families)
        }
        if return_normalization:
            return values, normalization
        return values
    def _evaluate_family(self, family, mean, covariance, normalization, cache):
        if not family.coordinate_factors:
            return np.asarray(normalization, dtype=complex)
        shape = (self.n_modes,) * len(family.axes)
        result = np.zeros(shape, dtype=complex)
        for assignment in np.ndindex(shape):
            slot_values = dict(zip(family.axes, assignment))
            indices = []
            for factor in family.coordinate_factors:
                index = self._node_offsets[factor.node] + slot_values[factor.slot]
                indices.extend([index] * factor.power)
            result[assignment] = normalization * self._moment_for_indices(
                mean,
                covariance,
                tuple(indices),
                cache,
            )
        return result


def _scaled_dense_normal_form(
        A, b, c, factors, nodes, n_modes, return_covariance=True):
    """Evaluate G0 after the exact block-diagonal Mehler transformation.

    The dense G0 solve and its eigenvalue-log determinant convention are
    unchanged.  Only the coordinates presented to them are transformed;
    returned moments are mapped back to the original physical coordinates.
    """
    from aries.gaussian.block_chain import (
        BlockChainIneligible, GaussianCoordinateScaling, chain_order_from_factors)

    nodes = tuple(nodes)
    try:
        order = chain_order_from_factors(factors, len(nodes), n_modes)
    except BlockChainIneligible:
        order = tuple(range(len(nodes)))
    scaling = GaussianCoordinateScaling.from_factors(
        factors, order, n_modes)
    scaled_A = np.array(A, dtype=complex, copy=True)
    scaled_b = np.array(b, dtype=complex, copy=True)
    scaling.scale_dense(scaled_A, scaled_b)
    scaled_mean, scaled_covariance = MomentEvaluator._mean_covariance(
        scaled_A, scaled_b, return_covariance=return_covariance)
    determinant_log = _dense_gaussian_logdet(scaled_A)
    normalization = scaling.normalization_from_logdet(
        c, scaled_b, scaled_mean, determinant_log)
    return (
        scaling.unscale_mean(scaled_mean),
        scaling.unscale_covariance(scaled_covariance),
        normalization,
        scaling,
        scaled_A,
        scaled_b,
    )
