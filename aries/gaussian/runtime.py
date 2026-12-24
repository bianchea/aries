"""Runtime context and execution wrapper for Gaussian molecular kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Optional

import numpy as np

from ..fields import FieldSpec
from ..fourier.quadrature import integrate_axis, fourier_axis, trapezoid_weights
from ..internal_gaussian_kernel import (
    DenseHarmonicSurface,
    DiagonalHarmonicSurface,
    DuschinskyHarmonicSurface,
    RuntimeContext,
)


def _as_1d_float_array(value, description):
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{description} cannot be empty")
    return array


@dataclass(frozen=True)
class TimeActionSpec:
    label: str
    action: str = "keep"
    values_ref: Optional[str] = None
    energy_axis_ref: Optional[str] = None

    def __post_init__(self):
        action = str(self.action).strip().lower()
        if action not in {"keep", "loop", "integrate", "fourier"}:
            raise ValueError(f"unsupported time action {self.action!r}")
        object.__setattr__(self, "label", str(self.label))
        object.__setattr__(self, "action", action)


def build_runtime_context(
    surfaces: Mapping[str, Any],
    coefficients: Mapping[str, Any],
    parameters: Optional[Mapping[str, Any]] = None,
    *,
    n_modes: Optional[int] = None,
    phase_tracking: bool = False,
    phase_tracking_threshold: float = math.pi / 2.0,
    stable_harmonic_prefactor: bool = True,
    gaussian_backend: str = "auto",
) -> RuntimeContext:
    """Build a RuntimeContext with pure data, independent of input format."""
    if n_modes is None and surfaces:
        first = next(iter(surfaces.values()))
        if isinstance(first, DiagonalHarmonicSurface):
            n_modes = np.asarray(first.frequencies).reshape(-1).shape[0]
        elif isinstance(first, DenseHarmonicSurface):
            n_modes = np.asarray(first.omega_matrix).shape[0]
        elif isinstance(first, DuschinskyHarmonicSurface):
            n_modes = np.asarray(first.frequencies).reshape(-1).shape[0]
    if n_modes is None:
        raise ValueError("could not infer n_modes from surfaces")
    return RuntimeContext(
        n_modes=n_modes,
        surfaces=surfaces,
        coefficients=coefficients,
        parameters=dict(parameters or {}),
        phase_tracking=phase_tracking,
        phase_tracking_threshold=phase_tracking_threshold,
        stable_harmonic_prefactor=stable_harmonic_prefactor,
        gaussian_backend=gaussian_backend,
    )


def new_runtime_context(ctx: RuntimeContext) -> RuntimeContext:
    """Create a shallow clone of RuntimeContext with isolated mutable caches."""
    return RuntimeContext(
        n_modes=ctx.n_modes,
        coefficients=ctx.coefficients,
        parameters=ctx.parameters,
        surfaces=ctx.surfaces,
        boundary_gaussian_data=ctx.boundary_gaussian_data,
        propagation_gaussian_data=ctx.propagation_gaussian_data,
        boundary_factor_provider=ctx.boundary_factor_provider,
        propagation_factor_provider=ctx.propagation_factor_provider,
        integration_weight_provider=ctx.integration_weight_provider,
        weight_functions=ctx.weight_functions,
        integration_grids=ctx.integration_grids,
        integration_cutoffs=ctx.integration_cutoffs,
        default_infinite_cutoff=ctx.default_infinite_cutoff,
        phase_tracking=ctx.phase_tracking,
        phase_tracking_threshold=ctx.phase_tracking_threshold,
        stable_harmonic_prefactor=ctx.stable_harmonic_prefactor,
        gaussian_backend=ctx.gaussian_backend,
        gaussian_dispatch_provenance=ctx.gaussian_dispatch_provenance,
    )


@dataclass
class MolecularKernel:
    """Compiled Gaussian graph paired with runtime numerical context."""

    compiled_kernel: object
    runtime_context: RuntimeContext
    field_specs: tuple[FieldSpec, ...] = ()
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        # Molecular topology, coefficient shapes and mode count are all known
        # here, before bandwidth preparation or any propagation-time loop.
        self.compiled_kernel.contraction_planner.bind(
            self.runtime_context.coefficients, self.runtime_context.n_modes)

    def evaluate(self, times=None):
        return self.compiled_kernel.evaluate(self.runtime_context, times)

    def evaluate_batch(self, times_batch):
        return self.compiled_kernel.evaluate_batch(self.runtime_context, times_batch)

    def evaluate_with_trace(self, trace, times=None):
        previous = self.runtime_context.trace
        self.runtime_context.trace = trace
        try:
            return self.compiled_kernel.evaluate(self.runtime_context, times)
        finally:
            self.runtime_context.trace = previous

    def capture_mehler_matrix(self, times=None):
        return self.compiled_kernel.capture_mehler_matrix(self.runtime_context, times)

    def evaluate_grid(self, time_grids, base_times=None):
        return self.compiled_kernel.evaluate_grid(
            self.runtime_context, time_grids, base_times=base_times
        )

    def integrate(self, base_times=None):
        return self.compiled_kernel.integrate(self.runtime_context, base_times=base_times)

    def propagation_time_actions(self) -> tuple[TimeActionSpec, ...]:
        specs = []
        by_label = {}
        for propagation in self.compiled_kernel.path.propagations:
            data = dict(propagation.data)
            spec = TimeActionSpec(
                propagation.time_label,
                data.get("time_action", "keep"),
                data.get("time_values"),
                data.get("energy_axis"),
            )
            existing = by_label.get(spec.label)
            if existing is not None:
                if existing != spec:
                    raise ValueError(f"time label {spec.label!r} has conflicting propagator actions")
                continue
            by_label[spec.label] = spec
            specs.append(spec)
        return tuple(specs)

    def evaluate_time_actions(
        self,
        runtime_context=None,
        time_values=None,
        energy_axes=None,
        base_times=None,
        fourier_sign=1,
    ):
        runtime = runtime_context or self.runtime_context
        specs = self.propagation_time_actions()
        if not specs:
            return self.compiled_kernel.evaluate(runtime, base_times)

        time_values = dict(time_values or {})
        energy_axes = dict(energy_axes or {})
        grids = {spec.label: self._resolve_time_values(spec, time_values) for spec in specs}
        for spec in specs:
            if spec.action in {"integrate", "fourier"} and len(grids[spec.label]) < 2:
                raise ValueError("integration grid requires at least two points")
        outputs = self.compiled_kernel.evaluate_grid(runtime, grids, base_times=base_times)
        for axis, spec in reversed(tuple(enumerate(specs))):
            if spec.action in {"keep", "loop"}:
                continue
            weights = trapezoid_weights(grids[spec.label])
            if spec.action == "integrate":
                outputs = {
                    output_id: integrate_axis(
                        np.asarray(value, complex), grids[spec.label], axis=axis,
                        weights=weights)
                    for output_id, value in outputs.items()
                }
                continue
            if spec.action == "fourier":
                energy_axis = self._resolve_energy_axis(spec, energy_axes)
                outputs = {
                    output_id: fourier_axis(
                        value, grids[spec.label], energy_axis,
                        axis=axis, sign=fourier_sign,
                        weights=weights)
                    for output_id, value in outputs.items()
                }
        return outputs

    def _resolve_time_values(self, spec, overrides):
        value = overrides.get(spec.label, spec.values_ref)
        if value is None:
            raise ValueError(f"time action for {spec.label!r} requires time_values")
        return _as_1d_float_array(value, f"time values for {spec.label!r}")

    def _resolve_energy_axis(self, spec, overrides):
        value = overrides.get(spec.label)
        if value is None:
            value = overrides.get(spec.energy_axis_ref, spec.energy_axis_ref)
        if value is None:
            raise ValueError(f"fourier time action for {spec.label!r} requires energy_axis")
        return _as_1d_float_array(value, f"energy axis for {spec.label!r}")

    def new_worker_kernel(self) -> MolecularKernel:
        """Create an isolated MolecularKernel with a fresh RuntimeContext."""
        return MolecularKernel(
            compiled_kernel=self.compiled_kernel,
            runtime_context=new_runtime_context(self.runtime_context),
            field_specs=self.field_specs,
            metadata=self.metadata,
        )

    def new_runtime_context(self) -> RuntimeContext:
        """Create a fresh RuntimeContext with isolated caches."""
        return new_runtime_context(self.runtime_context)


__all__ = (
    "MolecularKernel",
    "TimeActionSpec",
    "build_runtime_context",
    "new_runtime_context",
)
