"""Molecular role and transition records for response binding."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

from .schema import RoleBindingError

if TYPE_CHECKING:
    from .molecular_model import MolecularModel


@dataclass(frozen=True)
class RoleObject:
    object_id: str
    role: str
    values: Mapping[str, str]
    transitions: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))


@dataclass(frozen=True)
class CalculationInput:
    path: Path
    channel: str | None
    surfaces: tuple
    fields: tuple
    operators: tuple
    numerical: Mapping[str, Mapping[str, str]]
    backend_model: "MolecularModel | None" = None


@dataclass(frozen=True)
class TransitionSpec:
    transition_id: str
    from_surface: str
    to_surface: str
    direction: str
    property_ref: str | None = None

    def __post_init__(self):
        direction = self.direction.strip().lower()
        if not direction and self.from_surface == self.to_surface:
            direction = "diagonal"
        if direction not in {"raising", "lowering", "diagonal", "algebraic"}:
            raise RoleBindingError(
                "transition %r direction must be raising, lowering, diagonal, or algebraic" %
                self.transition_id)
        object.__setattr__(self, "direction", direction)
