from types import SimpleNamespace

import numpy as np
import pytest

from aries.acquisition import (ACQUISITIONS, Acquisition, DifferentialIntensity,
                              EmittedField, EmittedIntensity, Polarization,
                              ReferenceIntensity,
                              resolve_acquisition)
from aries.acquisition.reference_intensity import PolarizationIntensity
from aries.core import (DataStage, Domain, LabeledTensorSet, ProvenanceGraph,
                        QuantityKind, QuantitySpec)
from aries.results import ResponseDataset
from aries.spectroscopy.acquisition_parser import parse_acquisition


def _evaluate(acquisition, response, fields, optics):
    """Exercise execution assembly, then the physical functional."""
    from aries.execution.coherent import CoherentGroup, assemble_response
    from aries.acquisition.base import OpticalContext
    ids = tuple(getattr(optics, 'pathway_input_ids', ()))
    axis = getattr(optics, 'coherent_pathway_axis', None)
    group = CoherentGroup(tuple(getattr(optics, 'pathway_group_identity', ())), ids, axis,
        getattr(optics, 'pathways_assembled', not ids and axis is None))
    assembled = assemble_response(response, optics.input_id, group)
    context = OpticalContext(optics.input_id, optics.output_spec,
        getattr(optics, 'frequency', ()), getattr(optics, 'local_oscillator', None))
    return acquisition.evaluate(assembled, fields, context)


def _response(value):
    spec = QuantitySpec("p", QuantityKind.POLARIZATION, DataStage.RESPONSE,
                        Domain.FREQUENCY, ("omega",), units="au")
    return ResponseDataset(LabeledTensorSet(
        {"omega": np.array([2.0])}, {"p": np.asarray([value], complex)},
        {"p": spec}), ProvenanceGraph())


def _scalar_output():
    return QuantitySpec("signal", QuantityKind.SCALAR_OBSERVABLE,
                        DataStage.MEASUREMENT, Domain.FREQUENCY,
                        ("omega",), units="au^2")


def test_acquisition_registry_and_field_arity():
    assert set(ACQUISITIONS) == {"A", "|A|2", "P", "E", "|E|2", "I", "dI", "Abs", "C"}
    assert all(issubclass(cls, Acquisition) for cls in ACQUISITIONS.values())
    assert resolve_acquisition("I").n_fields == 1
    assert parse_acquisition("I[pump]").reference == "pump"
    assert parse_acquisition("dI[pump;lo]").reference == "lo"
    assert parse_acquisition("I").reference is None
    assert isinstance(resolve_acquisition("I", field_count=0), PolarizationIntensity)
    assert isinstance(resolve_acquisition("I", field_count=1), ReferenceIntensity)
    with pytest.raises(ValueError, match=r"requires explicit \[channel;reference\]"):
        parse_acquisition("dI[pump]")


def test_emitted_intensity_squares_after_channel_coherent_sum():
    optics = SimpleNamespace(input_id="p", output_spec=_scalar_output(),
                             frequency=np.array([2.0]))
    acquisition = EmittedIntensity()

    # Two compatible molecular paths have already formed this channel's P=1+2.
    same_mode = _evaluate(acquisition, _response(1 + 2), (), optics)
    value = same_mode.variables["signal"][0]
    assert value == pytest.approx(abs(1j * 2.0 * 3.0) ** 2)

    # Distinguishable optical modes are measured separately by separate calls.
    first = _evaluate(acquisition, _response(1), (), optics).variables["signal"][0]
    second = _evaluate(acquisition, _response(2), (), optics).variables["signal"][0]
    assert first + second == pytest.approx(20.0)
    assert first + second != pytest.approx(value)


def test_acquisition_coherently_sums_prepared_pathway_group_before_measurement():
    spec = QuantitySpec("group", QuantityKind.POLARIZATION, DataStage.RESPONSE,
                        Domain.FREQUENCY, ("pathway",), units="au")
    response = ResponseDataset(LabeledTensorSet(
        {"pathway": np.arange(2)}, {"group": np.array([1 + 1j, 2 - 1j])},
        {"group": spec}), ProvenanceGraph())
    polarization_spec = QuantitySpec(
        "P", QuantityKind.POLARIZATION, DataStage.MEASUREMENT,
        Domain.FREQUENCY, (), units="au")
    optics = SimpleNamespace(input_id="group", output_spec=polarization_spec,
                             coherent_pathway_axis=-1,
                             frequency=np.array(2.0))
    result = _evaluate(Polarization(), response, (), optics)
    assert result.variables["P"] == pytest.approx(3 + 0j)

    optics.output_spec = QuantitySpec(
        "signal", QuantityKind.SCALAR_OBSERVABLE, DataStage.MEASUREMENT,
        Domain.FREQUENCY, (), units="au^2")
    intensity = _evaluate(EmittedIntensity(), response, (), optics)
    assert intensity.variables["signal"] == pytest.approx(36.0)


def test_explicit_pathway_variables_match_axis_aggregate_and_reject_partial_group():
    source = QuantitySpec("response", QuantityKind.POLARIZATION,
        DataStage.RESPONSE, Domain.FREQUENCY, ("omega",), units="au")
    p1_spec = QuantitySpec("p1", QuantityKind.POLARIZATION,
        DataStage.RESPONSE, Domain.FREQUENCY, ("omega",), units="au")
    p2_spec = QuantitySpec("p2", QuantityKind.POLARIZATION,
        DataStage.RESPONSE, Domain.FREQUENCY, ("omega",), units="au")
    polarization_output = QuantitySpec("signal", QuantityKind.POLARIZATION,
        DataStage.MEASUREMENT, Domain.FREQUENCY, ("omega",), units="au")
    explicit = SimpleNamespace(input_id="response", output_spec=polarization_output,
        pathway_input_ids=("p1", "p2"),
        pathway_group_identity=("history-1", "history-2"),
        frequency=np.array([2.0]))
    response = ResponseDataset(LabeledTensorSet(
        {"omega": np.array([2.0])},
        {"response": np.array([3 + 0j]), "p1": np.array([1 + 1j]),
         "p2": np.array([2 - 1j])},
        {"response": source, "p1": p1_spec, "p2": p2_spec},
        {"coherent_pathway_group": ("history-1", "history-2")}),
        ProvenanceGraph())
    summed = _evaluate(Polarization(), response, (), explicit)
    np.testing.assert_array_equal(summed.variables["signal"], [3 + 0j])

    field_output = QuantitySpec("field", QuantityKind.EMITTED_FIELD,
        DataStage.MEASUREMENT, Domain.FREQUENCY, ("omega",), units="au")
    explicit.output_spec = field_output
    emitted = _evaluate(EmittedField(), response, (), explicit)
    np.testing.assert_array_equal(emitted.variables["field"], [6j])

    intensity_output = _scalar_output()
    explicit.output_spec = intensity_output
    intensity = _evaluate(EmittedIntensity(), response, (), explicit)
    np.testing.assert_array_equal(intensity.variables["signal"], [36.0])
    explicit.local_oscillator = np.array([1j])
    reference = _evaluate(ReferenceIntensity(), response, (object(),), explicit)
    np.testing.assert_array_equal(reference.variables["signal"], [12.0])

    axis_spec = QuantitySpec("response", QuantityKind.POLARIZATION,
        DataStage.RESPONSE, Domain.FREQUENCY, ("pathway", "omega"), units="au")
    axis_response = ResponseDataset(LabeledTensorSet(
        {"pathway": np.arange(2), "omega": np.array([2.0])},
        {"response": np.array([[1 + 1j], [2 - 1j]])},
        {"response": axis_spec},
        {"coherent_pathway_group": ("history-1", "history-2")}),
        ProvenanceGraph())
    axis_optics = SimpleNamespace(input_id="response", output_spec=polarization_output,
        coherent_pathway_axis="pathway", pathway_group_identity=("history-1", "history-2"),
        frequency=np.array([2.0]))
    axis_summed = _evaluate(Polarization(), axis_response, (), axis_optics)
    np.testing.assert_array_equal(summed.variables["signal"],
                                  axis_summed.variables["signal"])

    incomplete = ResponseDataset(LabeledTensorSet(
        {"omega": np.array([2.0])}, {"response": np.array([1 + 0j]),
         "p1": np.array([1 + 0j])}, {"response": source, "p1": p1_spec},
        {"coherent_pathway_group": ("history-1", "history-2")}),
        ProvenanceGraph())
    with pytest.raises(ValueError, match="incomplete prepared pathway group"):
        _evaluate(Polarization(), incomplete, (), explicit)

    assembled = ResponseDataset(LabeledTensorSet(
        {"omega": np.array([2.0])}, {"response": np.array([3 + 0j])},
        {"response": source},
        {"coherent_pathway_group": ("history-1", "history-2")}),
        ProvenanceGraph())
    assembled_optics = SimpleNamespace(input_id="response", output_spec=polarization_output,
        pathway_input_ids=("p1", "p2"),
        pathway_group_identity=("history-1", "history-2"),
        pathways_assembled=True, frequency=np.array([2.0]))
    assembled_result = _evaluate(Polarization(), assembled, (), assembled_optics)
    np.testing.assert_array_equal(assembled_result.variables["signal"], [3 + 0j])
    assembled_optics.pathway_group_identity = ("history-1", "different-history")
    with pytest.raises(ValueError, match="membership does not match"):
        _evaluate(Polarization(), assembled, (), assembled_optics)
    assembled_optics.pathway_group_identity = ("history-1", "history-1")
    with pytest.raises(ValueError, match="duplicate histories"):
        _evaluate(Polarization(), assembled, (), assembled_optics)
    assembled_optics.pathway_group_identity = ("history-1", "history-2")
    assembled_optics.pathway_input_ids = ("p1", "p1")
    with pytest.raises(ValueError, match="duplicate identifiers"):
        _evaluate(Polarization(), assembled, (), assembled_optics)

    wrong_shape = ResponseDataset(LabeledTensorSet(
        {"omega": np.array([2.0])},
        {"response": np.array([3 + 0j]), "p1": np.array([1 + 0j]),
         "p2": np.array([2 + 0j, 4 + 0j])},
        {"response": source, "p1": p1_spec, "p2": p2_spec},
        {"coherent_pathway_group": ("history-1", "history-2")}),
        ProvenanceGraph())
    assembled_optics.pathway_input_ids = ("p1", "p2")
    assembled_optics.pathways_assembled = False
    with pytest.raises(ValueError, match="incompatible shapes"):
        _evaluate(Polarization(), wrong_shape, (), assembled_optics)


def test_prepared_chronology_membership_is_the_executed_coordinate_group():
    from types import SimpleNamespace
    from aries.spectroscopy.execution import _executed_pathways

    def history(identifier, *roles):
        return SimpleNamespace(pathway_id=identifier, actions=tuple(
            SimpleNamespace(field_role=role, field_component="positive",
                field_factors=((role, "positive"),)) for role in roles))

    paths = (history("abc", "A", "B", "C"),
             history("bac", "B", "A", "C"),
             history("cba", "C", "B", "A"))
    selected = _executed_pathways(paths, "response_coordinate_grid", ("B", "A", "C"))
    assert tuple(path.pathway_id for path in selected) == ("bac",)
    assert _executed_pathways(paths, "finite_pulse_multitime", ("B", "A", "C")) == paths

    from aries.spectroscopy.response_measurement import response_acquisition
    from aries.spectroscopy.schema import SignalKind
    bound_program = SimpleNamespace(
        definition=SimpleNamespace(channel=lambda _name: SimpleNamespace(axis_operations=())),
        experiment=SimpleNamespace(fields={}, bindings={}))
    plan = SimpleNamespace(bound_program=bound_program, temporal_plan=None,
        numerical_policy=SimpleNamespace(temporal=None), response_weighting=None)
    channel = SimpleNamespace(name="main", signal_kind=SignalKind.POLARIZATION,
        detector="P", reference_field_role=None)
    _, (_acquisition, _fields, optics, group) = response_acquisition(
        plan, channel, (), bound_channel=None, pathway_members=selected)
    assert group.assembled
    assert not hasattr(optics, "pathway_input_ids")
    assert group.history_ids == ("bac",)


@pytest.mark.parametrize("cls", [ReferenceIntensity, DifferentialIntensity])
def test_reference_is_applied_once_after_channel_assembly(cls):
    calls = []

    class Field:
        def evaluate(self, time, component):
            calls.append(time)
            return 1j

    optics = SimpleNamespace(input_id="p", output_spec=_scalar_output(),
        frequency=np.array([2.0]), local_oscillator=np.array([1j]))

    response = _response(3)
    result = _evaluate(cls(), response, (Field(),), optics)
    # The field is resolved by preparation, outside the acquisition physics.
    assert calls == []
    assert result.variables["signal"][0] == pytest.approx(12.0)
