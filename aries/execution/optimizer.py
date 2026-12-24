"""Exact fusion lowering which preserves semantic stage provenance."""

from __future__ import annotations

from dataclasses import dataclass

from .semantic_plan import SemanticExecutionPlan, stage_identity


@dataclass(frozen=True)
class FusionRecord:
    operation: str
    semantic_stage: str
    executed_stage: str
    proof: str


@dataclass(frozen=True)
class LoweredExecutionPlan:
    semantic_plan: SemanticExecutionPlan
    fusions: tuple[FusionRecord, ...]
    identity: str


class ExactFusionOptimizer:
    """Fuse only declared linear operations across numerical boundaries."""

    _PROOFS = {
        "HistoryResponseMap": "linear map applied independently before quadrature",
        "PolarizationContraction": "fixed linear tensor contraction",
        "ChannelLinearCombination": "fixed linear combination before nonlinear measurement",
    }

    def lower(self, semantic_plan, requested_fusions=()):
        records = []
        for operation, semantic_stage, executed_stage in requested_fusions:
            try:
                proof = self._PROOFS[operation]
            except KeyError as exc:
                raise ValueError(
                    f"fusion {operation!r} has no exact linearity proof") from exc
            if semantic_stage == "measurement" and operation not in {
                    "PolarizationContraction"}:
                raise ValueError("nonlinear measurement cannot move across response integration")
            records.append(FusionRecord(operation, semantic_stage,
                                        executed_stage, proof))
        identity = stage_identity("lowered_execution", {
            "semantic": semantic_plan.identity, "fusions": records})
        return LoweredExecutionPlan(semantic_plan, tuple(records), identity)
