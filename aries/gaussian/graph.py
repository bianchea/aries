"""Hilbert and Liouville graph specifications and branch lowering."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional, Tuple


class Branch(str, Enum):
    """Physical side of a Liouville-space pathway."""

    KET = "ket"
    BRA = "bra"


@dataclass(frozen=True, order=True)
class SymbolicBlockKey:
    branch: Branch
    node_id: str


@dataclass(frozen=True, order=True)
class CoordinateKey:
    block: SymbolicBlockKey
    slot: str


@dataclass(frozen=True, order=True)
class IntegrationBlockKey:
    id: str
    dimension: Optional[int] = None
    coordinate_frame: str = "reference"

    def __post_init__(self):
        if self.dimension is not None and int(self.dimension) < 1:
            raise ValueError("integration block dimension must be positive")


@dataclass(frozen=True)
class CoordinateAliasMap:
    """Map physical branch nodes to independent Gaussian variables."""

    symbolic_to_integration: Mapping[SymbolicBlockKey, IntegrationBlockKey]

    def __post_init__(self):
        mapping = dict(self.symbolic_to_integration)
        for symbolic, block in mapping.items():
            if not isinstance(symbolic, SymbolicBlockKey):
                raise TypeError("coordinate aliases require SymbolicBlockKey keys")
            if not isinstance(block, IntegrationBlockKey):
                raise TypeError("coordinate aliases require IntegrationBlockKey values")
        object.__setattr__(self, "symbolic_to_integration", mapping)

    def integration_block(self, branch, node_id):
        return self.symbolic_to_integration[SymbolicBlockKey(Branch(branch), str(node_id))]


def _time_label(time_model: Any) -> str:
    if isinstance(time_model, str):
        return time_model
    label = getattr(time_model, "label", None)
    if label is None:
        raise TypeError("time model must be a string or have a label attribute")
    return str(label)


@dataclass(frozen=True)
class CoordinateFactor:
    """Symbolic coordinate factor Q(node, slot)**power."""

    node: str
    slot: str
    power: int = 1
    branch: Optional[str] = None
    coordinate_map: tuple[str, str] | None = None

    def __post_init__(self):
        if self.coordinate_map is not None:
            if len(self.coordinate_map) != 2:
                raise ValueError("coordinate map requires matrix and shift coefficient references")
            object.__setattr__(self, "coordinate_map", tuple(self.coordinate_map))
        if int(self.power) < 1:
            raise ValueError("coordinate factor power must be positive")
        object.__setattr__(self, "node", str(self.node))
        object.__setattr__(self, "slot", str(self.slot))
        object.__setattr__(self, "power", int(self.power))
        if self.branch is not None:
            branch = Branch(self.branch).value
            object.__setattr__(self, "branch", branch)


@dataclass(frozen=True)
class CoefficientFactor:
    """Runtime coefficient tensor with symbolic indices."""

    name: str
    indices: Tuple[str, ...]
    array_ref: str
    conjugate: bool = False

    def __post_init__(self):
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "indices", tuple(str(index) for index in self.indices))
        object.__setattr__(self, "array_ref", str(self.array_ref))
        object.__setattr__(self, "conjugate", bool(self.conjugate))


@dataclass(frozen=True)
class LocalExpansionTerm:
    """One local insertion expansion term."""

    coefficient_factors: Tuple[CoefficientFactor, ...] = ()
    coordinate_factors: Tuple[CoordinateFactor, ...] = ()
    order_labels: Mapping[str, int] = field(default_factory=dict)
    scale: complex = 1.0 + 0.0j

    def __post_init__(self):
        object.__setattr__(self, "coefficient_factors", tuple(self.coefficient_factors))
        object.__setattr__(self, "coordinate_factors", tuple(self.coordinate_factors))
        labels = {str(key): int(value) for key, value in dict(self.order_labels).items()}
        object.__setattr__(self, "order_labels", labels)
        object.__setattr__(self, "scale", complex(self.scale))


@dataclass(frozen=True)
class BoundarySpec:
    """Boundary condition on one coordinate node."""

    boundary_id: str
    node: str
    surface: str
    kind: str = "ground"
    data: Mapping[str, Any] = field(default_factory=dict)
    expansion_terms: Tuple[LocalExpansionTerm, ...] = ()
    branch: str = "ket"
    conjugate: bool = False

    def __post_init__(self):
        object.__setattr__(self, "boundary_id", str(self.boundary_id))
        object.__setattr__(self, "node", str(self.node))
        object.__setattr__(self, "surface", str(self.surface))
        object.__setattr__(self, "kind", str(self.kind))
        object.__setattr__(self, "expansion_terms", tuple(self.expansion_terms))


@dataclass(frozen=True)
class InteractionSpec:
    """Operator insertion at one coordinate node."""

    interaction_id: str
    node: str
    operator_ref: str
    expansion_terms: Tuple[LocalExpansionTerm, ...]
    surface_transition: Optional[Tuple[str, str]] = None
    field_refs: Tuple[str, ...] = ()
    field_action: Optional[str] = None
    branch: str = "ket"
    conjugate: bool = False

    def __post_init__(self):
        object.__setattr__(self, "interaction_id", str(self.interaction_id))
        object.__setattr__(self, "node", str(self.node))
        object.__setattr__(self, "operator_ref", str(self.operator_ref))
        object.__setattr__(self, "expansion_terms", tuple(self.expansion_terms))
        object.__setattr__(self, "field_refs", tuple(str(ref) for ref in self.field_refs))
        if not self.expansion_terms:
            raise ValueError("interaction expansion_terms cannot be empty")


@dataclass(frozen=True)
class PropagationInsertionSpec:
    """Perturbative insertion attached to a propagation edge."""

    insertion_id: str
    edge_id: str
    kind: str
    expansion_terms: Tuple[LocalExpansionTerm, ...]
    backend: str = "derivative"
    order: int = 1
    data: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "insertion_id", str(self.insertion_id))
        object.__setattr__(self, "edge_id", str(self.edge_id))
        object.__setattr__(self, "kind", str(self.kind))
        object.__setattr__(self, "backend", str(self.backend))
        object.__setattr__(self, "expansion_terms", tuple(self.expansion_terms))
        object.__setattr__(self, "order", int(self.order))
        if not self.expansion_terms:
            raise ValueError("propagation insertion expansion_terms cannot be empty")


@dataclass(frozen=True)
class PropagationSpec:
    """Gaussian propagation edge between two coordinate nodes."""

    edge_id: str
    start_node: str
    end_node: str
    surface: str
    time_model: Any
    branch: str = "ket"
    conjugate: bool = False
    perturbations: Tuple[PropagationInsertionSpec, ...] = ()
    data: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "edge_id", str(self.edge_id))
        object.__setattr__(self, "start_node", str(self.start_node))
        object.__setattr__(self, "end_node", str(self.end_node))
        object.__setattr__(self, "surface", str(self.surface))
        object.__setattr__(self, "perturbations", tuple(self.perturbations))
        _time_label(self.time_model)

    @property
    def time_label(self) -> str:
        return _time_label(self.time_model)


@dataclass(frozen=True)
class OutputSpec:
    """Requested output tensor from the contraction planner."""

    output_id: str = "kernel"
    indices: Tuple[str, ...] = ()
    mode: str = "time_domain"

    def __post_init__(self):
        object.__setattr__(self, "output_id", str(self.output_id))
        object.__setattr__(self, "indices", tuple(str(index) for index in self.indices))
        object.__setattr__(self, "mode", str(self.mode))


@dataclass(frozen=True)
class GaussianClosureKey:
    """Semantic identity for Gaussian work shareable by algebraic outputs."""

    model_identity: str
    graph_identity: str


@dataclass(frozen=True)
class ApproximationSpec:
    """Approximation-order filter for multiplied insertion products."""

    max_orders: Mapping[str, int] = field(default_factory=dict)
    max_total_order: Optional[int] = None
    forbidden_mixed_orders: Tuple[Tuple[str, str], ...] = ()

    def __post_init__(self):
        max_orders = {str(key): int(value) for key, value in dict(self.max_orders).items()}
        object.__setattr__(self, "max_orders", max_orders)
        if self.max_total_order is not None:
            object.__setattr__(self, "max_total_order", int(self.max_total_order))
        pairs = tuple((str(left), str(right)) for left, right in self.forbidden_mixed_orders)
        object.__setattr__(self, "forbidden_mixed_orders", pairs)

    def allows(self, order_labels: Mapping[str, int]) -> bool:
        labels = {str(key): int(value) for key, value in dict(order_labels).items()}
        for key, max_order in self.max_orders.items():
            if labels.get(key, 0) > max_order:
                return False
        if self.max_total_order is not None:
            if sum(value for value in labels.values() if value > 0) > self.max_total_order:
                return False
        for left, right in self.forbidden_mixed_orders:
            if labels.get(left, 0) > 0 and labels.get(right, 0) > 0:
                return False
        return True


@dataclass(frozen=True)
class IntegrationVariable:
    """Numerical integration variable."""

    label: str
    lower: float = 0.0
    upper: Optional[float] = None
    points: int = 128

    def __post_init__(self):
        object.__setattr__(self, "label", str(self.label))
        object.__setattr__(self, "lower", float(self.lower))
        if self.upper is not None:
            object.__setattr__(self, "upper", float(self.upper))
        object.__setattr__(self, "points", int(self.points))
        if self.points < 2:
            raise ValueError("integration variables require at least two points")


@dataclass(frozen=True)
class IntegrationSpec:
    """Numerical time-integration plan."""

    variables: Tuple[IntegrationVariable, ...]
    weight_ref: Optional[str] = None
    method: str = "trapezoid"

    def __post_init__(self):
        object.__setattr__(self, "variables", tuple(self.variables))
        object.__setattr__(self, "method", str(self.method))
        if self.method != "trapezoid":
            raise ValueError("only trapezoid integration is implemented")


@dataclass(frozen=True)
class AmplitudePathSpec:
    """Single-branch amplitude-path specification."""

    nodes: Tuple[str, ...]
    propagations: Tuple[PropagationSpec, ...] = ()
    boundaries: Tuple[BoundarySpec, ...] = ()
    interactions: Tuple[InteractionSpec, ...] = ()
    propagation_insertions: Tuple[PropagationInsertionSpec, ...] = ()
    lasers: Tuple[Any, ...] = ()
    output: OutputSpec = field(default_factory=OutputSpec)
    approximation: ApproximationSpec = field(default_factory=ApproximationSpec)
    integration: Optional[IntegrationSpec] = None

    def __post_init__(self):
        nodes = tuple(str(node) for node in self.nodes)
        if len(set(nodes)) != len(nodes):
            raise ValueError("path nodes must be unique")
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "propagations", tuple(self.propagations))
        object.__setattr__(self, "boundaries", tuple(self.boundaries))
        object.__setattr__(self, "interactions", tuple(self.interactions))
        object.__setattr__(self, "propagation_insertions", tuple(self.propagation_insertions))
        object.__setattr__(self, "lasers", tuple(self.lasers))
        self._validate_references()

    def _validate_references(self):
        node_set = set(self.nodes)
        ids = set()
        for boundary in self.boundaries:
            if boundary.boundary_id in ids:
                raise ValueError("duplicate boundary id %r" % boundary.boundary_id)
            ids.add(boundary.boundary_id)
            if boundary.node not in node_set:
                raise ValueError("boundary %r references unknown node" % boundary.boundary_id)
        ids = set()
        for interaction in self.interactions:
            if interaction.interaction_id in ids:
                raise ValueError("duplicate interaction id %r" % interaction.interaction_id)
            ids.add(interaction.interaction_id)
            if interaction.node not in node_set:
                raise ValueError("interaction %r references unknown node" % interaction.interaction_id)
        edge_ids = set()
        for propagation in self.propagations:
            if propagation.edge_id in edge_ids:
                raise ValueError("duplicate propagation id %r" % propagation.edge_id)
            edge_ids.add(propagation.edge_id)
            if propagation.start_node not in node_set or propagation.end_node not in node_set:
                raise ValueError("propagation %r references unknown node" % propagation.edge_id)
        for insertion in self.propagation_insertions:
            if insertion.edge_id not in edge_ids:
                raise ValueError("insertion %r references unknown edge" % insertion.insertion_id)
        laser_ids = set()
        for laser in self.lasers:
            if laser.field_id in laser_ids:
                raise ValueError("duplicate laser id %r" % laser.field_id)
            laser_ids.add(laser.field_id)
        for interaction in self.interactions:
            missing = set(interaction.field_refs) - laser_ids
            if missing:
                raise ValueError(
                    "interaction %r references unknown laser(s) %r"
                    % (interaction.interaction_id, tuple(sorted(missing)))
                )


@dataclass(frozen=True)
class LiouvilleIntervalSpec:
    interval_id: str
    time_label: str
    ket_surface: str
    bra_surface: str


@dataclass(frozen=True)
class LiouvilleInteractionSpec:
    interaction_id: str
    sequence_index: int
    node_index: int
    branch: Branch
    operator_ref: str
    expansion_terms: Tuple[LocalExpansionTerm, ...]
    from_surface: str
    to_surface: str
    field_refs: Tuple[str, ...] = ()
    field_component: Optional[str] = None
    extra_prefactor: complex = 1.0 + 0.0j

    def __post_init__(self):
        object.__setattr__(self, "branch", Branch(self.branch))
        object.__setattr__(self, "expansion_terms", tuple(self.expansion_terms))
        object.__setattr__(self, "field_refs", tuple(self.field_refs))


@dataclass(frozen=True)
class LiouvilleBoundarySpec:
    boundary_id: str
    ket_node_index: int
    bra_node_index: int
    ket_surface: str
    bra_surface: str
    coordinate_frame: str = "reference"
    kind: str = "pure_product"


@dataclass(frozen=True)
class LiouvilleReadoutSpec:
    readout_id: str
    ket_node_index: int
    bra_node_index: int
    operator_ref: str
    expansion_terms: Tuple[LocalExpansionTerm, ...]
    ket_surface: str
    bra_surface: str
    coordinate_frame: str = "reference"


@dataclass(frozen=True)
class LiouvillePathSpec:
    """Generic explicit-surface-pair Liouville pathway."""

    initial_ket_surface: str
    initial_bra_surface: str
    intervals: Tuple[LiouvilleIntervalSpec, ...]
    interactions: Tuple[LiouvilleInteractionSpec, ...]
    initial_boundary: LiouvilleBoundarySpec
    readouts: Tuple[LiouvilleReadoutSpec, ...]
    lasers: Tuple[Any, ...] = ()
    output: OutputSpec = field(default_factory=OutputSpec)
    approximation: ApproximationSpec = field(default_factory=ApproximationSpec)
    pathway_prefactor: complex = 1.0 + 0.0j
    coordinate_frame: str = "reference"
    transform_metadata: Mapping[str, int] = field(default_factory=dict)
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "intervals", tuple(self.intervals))
        object.__setattr__(self, "interactions", tuple(self.interactions))
        object.__setattr__(self, "readouts", tuple(self.readouts))
        object.__setattr__(self, "lasers", tuple(self.lasers))
        if not self.intervals:
            raise ValueError("Liouville paths require at least one interval")
        if not self.readouts:
            raise ValueError("Liouville paths require at least one readout")


@dataclass(frozen=True)
class LoweredGaussianGraph:
    """Graph-neutral input consumed by the Gaussian compiler/runtime.

    Frontend graph types lower into this object.  It deliberately contains no
    amplitude-, Liouville-, or spectroscopy-specific semantics.
    """

    nodes: Tuple[str, ...]
    propagations: Tuple[PropagationSpec, ...] = ()
    boundaries: Tuple[BoundarySpec, ...] = ()
    interactions: Tuple[InteractionSpec, ...] = ()
    propagation_insertions: Tuple[PropagationInsertionSpec, ...] = ()
    lasers: Tuple[Any, ...] = ()
    output: OutputSpec = field(default_factory=OutputSpec)
    approximation: ApproximationSpec = field(default_factory=ApproximationSpec)
    integration: Optional[IntegrationSpec] = None
    graph_kind: str = "generic"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        nodes = tuple(str(node) for node in self.nodes)
        if not nodes or len(nodes) != len(set(nodes)):
            raise ValueError("lowered Gaussian graph nodes must be nonempty and unique")
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "propagations", tuple(self.propagations))
        object.__setattr__(self, "boundaries", tuple(self.boundaries))
        object.__setattr__(self, "interactions", tuple(self.interactions))
        object.__setattr__(self, "propagation_insertions", tuple(self.propagation_insertions))
        object.__setattr__(self, "lasers", tuple(self.lasers))
        node_set = set(nodes)
        for edge in self.propagations:
            if edge.start_node not in node_set or edge.end_node not in node_set:
                raise ValueError("lowered propagation references an unknown node")
        for item in self.boundaries + self.interactions:
            if item.node not in node_set:
                raise ValueError("lowered local factor references an unknown node")


def lower_amplitude_path(path):
    """Lower a public amplitude specification to the graph-neutral IR."""

    if not isinstance(path, AmplitudePathSpec):
        raise TypeError("lower_amplitude_path requires AmplitudePathSpec")
    return LoweredGaussianGraph(
        path.nodes,
        path.propagations,
        path.boundaries,
        path.interactions,
        path.propagation_insertions,
        path.lasers,
        path.output,
        path.approximation,
        path.integration,
        "amplitude",
        {},
    )


@dataclass(frozen=True)
class LoweredLiouvillePath:
    path: LoweredGaussianGraph
    alias_map: CoordinateAliasMap
    symbolic_nodes: Tuple[SymbolicBlockKey, ...]
    transform_metadata: Mapping[str, int]
    source_path: LiouvillePathSpec


def lower_liouville_path(path):
    """Lower a generic ket/bra path to the shared Gaussian-path backend.

    Branch nodes remain independent except where a local-trace readout aliases
    its two endpoints to a single integration block.
    """

    count = len(path.intervals)
    symbolic = tuple(
        SymbolicBlockKey(branch, f"n{index}")
        for branch in (Branch.KET, Branch.BRA)
        for index in range(count + 1)
    )
    aliases = {}
    for key in symbolic:
        aliases[key] = IntegrationBlockKey(
            f"{key.branch.value}_{key.node_id}", None, path.coordinate_frame
        )
    for readout in path.readouts:
        ket_key = SymbolicBlockKey(Branch.KET, f"n{readout.ket_node_index}")
        bra_key = SymbolicBlockKey(Branch.BRA, f"n{readout.bra_node_index}")
        if readout.coordinate_frame != path.coordinate_frame:
            raise ValueError("readout coordinate frame does not match graph coordinate frame")
        shared = IntegrationBlockKey(f"trace_{readout.readout_id}", None, path.coordinate_frame)
        aliases[ket_key] = shared
        aliases[bra_key] = shared
    alias_map = CoordinateAliasMap(aliases)
    nodes = []
    for key in symbolic:
        node = aliases[key].id
        if node not in nodes:
            nodes.append(node)

    def node_for(branch, index):
        return aliases[SymbolicBlockKey(Branch(branch), f"n{index}")].id

    propagations = []
    for index, interval in enumerate(path.intervals):
        propagations.extend(
            (
                PropagationSpec(
                    f"{interval.interval_id}:ket", node_for(Branch.KET, index),
                    node_for(Branch.KET, index + 1), interval.ket_surface,
                    interval.time_label, branch="ket",
                ),
                PropagationSpec(
                    f"{interval.interval_id}:bra", node_for(Branch.BRA, index),
                    node_for(Branch.BRA, index + 1), interval.bra_surface,
                    interval.time_label, branch="bra", conjugate=True,
                ),
            )
        )

    boundary = path.initial_boundary
    boundaries = (
        BoundarySpec(
            f"{boundary.boundary_id}:ket", node_for(Branch.KET, boundary.ket_node_index),
            boundary.ket_surface, branch="ket",
        ),
        BoundarySpec(
            f"{boundary.boundary_id}:bra", node_for(Branch.BRA, boundary.bra_node_index),
            boundary.bra_surface, branch="bra", conjugate=True,
        ),
    )
    interactions = []
    for item in sorted(path.interactions, key=lambda value: value.sequence_index):
        branch_scale = -1.0 if item.branch == Branch.BRA else 1.0
        terms = tuple(
            LocalExpansionTerm(
                term.coefficient_factors, term.coordinate_factors,
                term.order_labels, term.scale * branch_scale * item.extra_prefactor,
            )
            for term in item.expansion_terms
        )
        interactions.append(
            InteractionSpec(
                item.interaction_id, node_for(item.branch, item.node_index),
                item.operator_ref, terms,
                surface_transition=(item.from_surface, item.to_surface),
                field_refs=item.field_refs, field_action=item.field_component,
                branch=item.branch.value, conjugate=item.branch == Branch.BRA,
            )
        )
    for readout in path.readouts:
        terms = tuple(
            LocalExpansionTerm(
                term.coefficient_factors, term.coordinate_factors,
                term.order_labels, term.scale * path.pathway_prefactor,
            )
            for term in readout.expansion_terms
        )
        interactions.append(
            InteractionSpec(
                readout.readout_id, node_for(Branch.KET, readout.ket_node_index),
                readout.operator_ref, terms, branch="ket",
            )
        )
    lowered_path = LoweredGaussianGraph(
        tuple(nodes), tuple(propagations), boundaries, tuple(interactions),
        lasers=path.lasers, output=path.output, approximation=path.approximation,
        graph_kind="liouville",
        metadata={"transform_metadata": dict(path.transform_metadata)},
    )
    return LoweredLiouvillePath(
        lowered_path, alias_map, symbolic, dict(path.transform_metadata), path
    )
