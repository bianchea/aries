"""Semantic execution plan decomposed by physical responsibility."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json


def stage_identity(stage, payload):
    return hashlib.sha256(json.dumps(
        {"stage": stage, "payload": payload}, sort_keys=True, default=str,
        separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class MolecularKernelPlan:
    identity: str
    requested_components: tuple[str, ...] = ()
    requested_covariance_blocks: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResponseAssemblyPlan:
    identity: str
    operations: tuple[str, ...] = ()
    map_before_quadrature: bool = True


@dataclass(frozen=True)
class OperationPlan:
    """Mechanics shared by transform, measurement and presentation plans.

    Semantic ownership is carried by the corresponding field on
    :class:`SemanticExecutionPlan`; three identical container implementations
    previously added no invariant or behavior.
    """

    identity: str
    operations: tuple[str, ...] = ()


# Stage names retain the ownership vocabulary without duplicating
# storage or validation mechanics.
ResponseTransformPlan = OperationPlan
MeasurementPlan = OperationPlan
PresentationPlan = OperationPlan


@dataclass(frozen=True)
class SchedulingPlan:
    identity: str
    workers: int = 1
    blas_threads: int = 1


@dataclass(frozen=True)
class RetentionPolicy:
    keep_kernel: bool = False
    keep_pathways: bool = False
    keep_response: bool = True
    keep_observable: bool = True
    keep_presentation: bool = True


@dataclass(frozen=True)
class SemanticExecutionPlan:
    kernel: MolecularKernelPlan
    assembly: ResponseAssemblyPlan
    transforms: ResponseTransformPlan
    measurement: MeasurementPlan
    presentation: PresentationPlan
    scheduling: SchedulingPlan
    retention: RetentionPolicy = field(default_factory=RetentionPolicy)

    @property
    def identity(self):
        # Worker count is an execution preference, not scientific semantics.
        # Keep scheduling data in the plan for the executor, but out of the
        # identity used to cache and reproduce numerical results.
        return stage_identity("semantic_execution", {
            "kernel": self.kernel.identity, "assembly": self.assembly.identity,
            "transforms": self.transforms.identity,
            "measurement": self.measurement.identity,
            "presentation": self.presentation.identity,
            "retention": self.retention})


def stage_cache_identities(*, molecule, ht, pulse, quadrature, transform,
                           local_oscillator, geometry, instrument,
                           normalization, serialization):
    """Return minimal downstream cache identities for audit/tests."""
    kernel = stage_identity("kernel", {"molecule": molecule, "ht": ht})
    assembly = stage_identity("assembly", {
        "kernel": kernel, "pulse": pulse, "quadrature": quadrature})
    response_transform = stage_identity("response_transform", {
        "assembly": assembly, "transform": transform})
    measurement = stage_identity("measurement", {
        "transform": response_transform, "local_oscillator": local_oscillator,
        "geometry": geometry})
    presentation = stage_identity("presentation", {
        "measurement": measurement, "instrument": instrument,
        "normalization": normalization})
    writer = stage_identity("serialization", {
        "presentation": presentation, "format": serialization})
    return {"kernel": kernel, "assembly": assembly,
            "response_transform": response_transform,
            "measurement": measurement, "presentation": presentation,
            "serialization": writer}
