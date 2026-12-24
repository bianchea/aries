"""Typed Raman fixtures and an explicit two-vertex reference graph."""
import numpy as np

from aries.gaussian.model import (normalized_projection_expansion_terms,
    operator_terms, projection_frequencies, retarget_terms, typed_model_components)
from aries.gaussian.runtime import MolecularKernel, build_runtime_context
from aries.internal_gaussian_kernel import (AmplitudePathSpec, ApproximationSpec,
    BoundarySpec, InteractionSpec, OutputSpec, PropagationSpec, compile_kernel)
from aries.response.experiment import CompiledExperiment, MolecularResponseSpec
from aries.response.properties import PropertyBlock
from aries.spectroscopy.direct_gaussian import direct_compile_projected_chain
from aries.spectroscopy.molecular_model import MolecularModel, SurfaceData
from aries.spectroscopy.pathway_syntax import (AmplitudeState, AmplitudeInterval,
    ProjectedAmplitudePlan, PropertyUse)


def raman_model(omega_g, omega_e, displacement, mu_in, mu_out, J=None,
                mu_in_grad=None, mu_out_grad=None, energy=0.2):
    n = len(omega_g)
    surfaces = {
        "g": SurfaceData("g", dict(frequencies=np.asarray(omega_g),
                                   displacement=np.zeros(n), energy=0.0)),
        "e": SurfaceData("e", dict(frequencies=np.asarray(omega_e),
                                   displacement=np.asarray(displacement), energy=energy,
                                   duschinsky=np.eye(n) if J is None else J),
                         {"reference": "g"}),
    }

    def dipole(mu, grad, slot):
        values = {0: np.asarray(mu)}
        if grad is not None:
            values[1] = np.asarray(grad)
        return PropertyBlock("electric_dipole", "g", "e",
                             (slot,) if np.ndim(mu) else (), values)

    return MolecularModel(surfaces, {"mu_in": dipole(mu_in, mu_in_grad, "b"),
                                     "mu_out": dipole(mu_out, mu_out_grad, "a")})


def projected_response(model, final, initial=None):
    states = (AmplitudeState("g", "i"), AmplitudeState("e"), AmplitudeState("g", "f"))
    plan = ProjectedAmplitudePlan(states, (PropertyUse("mu_in"), PropertyUse("mu_out")),
        (AmplitudeInterval(states[1], states[0]),), {"i": initial or {}, "f": final})
    return direct_compile_projected_chain(plan, model, time_labels=("tau",),
        output_indices=("a", "b") if model.properties["mu_in"].optical_tensor_slots else ())


def explicit_response(model, final, initial=None):
    """Specify both projections directly, bypassing amplitude plan lowering."""
    surfaces, operators, coefficients = typed_model_components(model)

    def projection(label, node, quanta):
        terms = normalized_projection_expansion_terms(label, node, "g", quanta,
            projection_frequencies(surfaces["g"], "g"), coefficients)
        return BoundarySpec(label, node, "g", kind="projected",
            data={"quanta": quanta, "normalized": True}, expansion_terms=terms,
            branch="ket", conjugate=False)

    def interaction(node, key):
        op = operators[key]
        terms = operator_terms(key, node, op, int(op.get("expansion_order") or 0))
        return InteractionSpec(node, node, key,
            retarget_terms(terms, node, node, slot_namespace=node), field_refs=())

    indices = ("a", "b") if model.properties["mu_in"].optical_tensor_slots else ()
    path = AmplitudePathSpec(
        nodes=("start", "end"),
        boundaries=(projection("initial", "start", initial or {}),
                    projection("final", "end", final)),
        propagations=(PropagationSpec("edge", "start", "end", "e", "tau",
                      conjugate=False, data={"time_action": "keep"}),),
        interactions=(interaction("start", "mu_in"), interaction("end", "mu_out")),
        lasers=(), output=OutputSpec("alpha", indices), approximation=ApproximationSpec())
    kernel = MolecularKernel(compile_kernel(path), build_runtime_context(surfaces, coefficients), ())
    return CompiledExperiment(kernel, {}, (), MolecularResponseSpec("alpha"), None, {})
