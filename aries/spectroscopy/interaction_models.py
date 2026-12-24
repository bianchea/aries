"""Spectroscopy-neutral light/matter interaction action rules.

Interaction models are registered once here.  Spectroscopy declarations name
the primitive; they do not repeat its RWA or Liouville-sign algebra.
"""

from dataclasses import dataclass

from .schema import Branch, Direction, FieldComponent, SchemaError


@dataclass(frozen=True)
class ActionChoice:
    branch: Branch
    direction: Direction | None
    liouville_factor: complex

    @property
    def label(self):
        suffix = ("u" if self.direction is Direction.RAISING else
                  "d" if self.direction is Direction.LOWERING else "a")
        return ("K" if self.branch is Branch.KET else "B") + suffix


class InteractionModelRegistry:
    """Small fail-closed registry for symbolic interaction primitives."""

    def __init__(self):
        self._models = {}

    def register(self, name, factory):
        key = str(name).strip().lower()
        if not key or key in self._models:
            raise SchemaError(f"interaction model {name!r} is already registered")
        self._models[key] = factory

    def resolve(self, name):
        key = str(name).strip().lower()
        try:
            return self._models[key]
        except KeyError as exc:
            raise SchemaError(f"unsupported interaction model {name!r}") from exc

    def names(self):
        return tuple(sorted(self._models))


interaction_model_registry = InteractionModelRegistry()


def _electric_dipole_rwa(component):
    component = FieldComponent.parse(component)
    if component is FieldComponent.POSITIVE:
        return (ActionChoice(Branch.KET, Direction.RAISING, 1),
                ActionChoice(Branch.BRA, Direction.LOWERING, 1))
    return (ActionChoice(Branch.KET, Direction.LOWERING, 1),
            ActionChoice(Branch.BRA, Direction.RAISING, 1))


def _electric_dipole_full(component):
    FieldComponent.parse(component)
    return tuple(ActionChoice(branch, direction, 1)
                 for branch in Branch for direction in Direction)


interaction_model_registry.register("electric_dipole_rwa", _electric_dipole_rwa)
interaction_model_registry.register("electric_dipole_full", _electric_dipole_full)


def _algebraic_property_action(components):
    """Both commutator sides; electronic direction comes from property blocks."""
    for component in components:
        FieldComponent.parse(component)
    return (ActionChoice(Branch.KET, None, 1),
            ActionChoice(Branch.BRA, None, 1))


# These names encode coupling semantics and normalization ownership.  They do
# not select a spectroscopy and they never enter the Gaussian backend.
interaction_model_registry.register("dipole_linear", _algebraic_property_action)
interaction_model_registry.register(
    "polarizability_difference_frequency", _algebraic_property_action)
interaction_model_registry.register(
    "two_photon_sum_frequency", _algebraic_property_action)
interaction_model_registry.register("hyperpolarizability", _algebraic_property_action)


def _dipole_observation(components):
    """Field-free left insertion: signs specify molecular frequency only."""
    (component,) = components
    direction = {'positive': Direction.LOWERING,
                 'negative': Direction.RAISING, 'full': None}[str(component)]
    return (ActionChoice(Branch.KET, direction, 1),)


interaction_model_registry.register("dipole_observation", _dipole_observation)


def action_choices(interaction_model, component):
    """Return branch actions. Bra interactions carry the commutator minus sign."""
    factory = interaction_model_registry.resolve(interaction_model)
    components = tuple(component) if isinstance(component, (tuple, list)) else (component,)
    if interaction_model in {"electric_dipole_rwa", "electric_dipole_full"}:
        if len(components) != 1:
            raise SchemaError(f"{interaction_model} consumes exactly one field")
        return factory(components[0])
    return factory(components)
