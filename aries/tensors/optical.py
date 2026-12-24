"""Cartesian contractions and quadratic orientational tensor averages."""
import numpy as np


def isotropic_scattering_strength(tensor, incident, detector):
    """Quadratic SO(3) average of a rank-two scattering tensor."""
    from .orientational_average import isotropic_rank4
    tensor = np.asarray(tensor, complex)
    if tensor.shape[-2:] != (3, 3):
        raise ValueError("isotropic scattering requires a final (3,3) tensor")
    inputs = ((1.0, incident.vector),) if incident.coherent else incident.mixture
    outputs = ((1.0, detector.vector),) if detector.coherent else detector.mixture
    result = np.zeros(tensor.shape[:-2], complex)
    basis = np.eye(3)
    for wi, vi in inputs:
        for wo, vo in outputs:
            total = np.zeros(tensor.shape[:-2], complex)
            laboratory = (np.conjugate(vo), vi, vo, np.conjugate(vi))
            for a in range(3):
                for b in range(3):
                    for c in range(3):
                        for d in range(3):
                            total += (tensor[..., a, b] * np.conjugate(tensor[..., c, d]) *
                                      isotropic_rank4(
                                          (basis[a], basis[b], basis[c], basis[d]),
                                          laboratory))
            result += wi * wo * total
    return np.real_if_close(result).real


def signal_intensity(signal, detector):
    signal = np.asarray(signal, complex)
    if signal.shape[-1] != 3:
        raise ValueError("signal polarization must end in a Cartesian axis")
    outputs = (((1.0, detector.vector),) if detector.coherent else detector.mixture)
    total = 0.0
    for weight, outgoing in outputs:
        amplitude = np.einsum("a,...a->...", np.conjugate(outgoing), signal)
        total = total + weight * np.abs(amplitude) ** 2
    return total


def heterodyne_signal(signal, reference, detector):
    signal, reference = map(lambda x: np.asarray(x, complex), (signal, reference))
    if signal.shape[-1] != 3 or reference.shape[-1] != 3:
        raise ValueError("signal/reference must end in a Cartesian axis")
    outputs = (((1.0, detector.vector),) if detector.coherent else detector.mixture)
    total = 0.0
    for weight, outgoing in outputs:
        emitted = np.einsum("a,...a->...", outgoing.conj(), signal)
        local_oscillator = np.einsum("a,...a->...", outgoing.conj(), reference)
        total += weight * 2 * np.real(np.conjugate(local_oscillator) * emitted)
    return total


def contract_input_slots(tensor, states):
    """Return weighted coherent realizations; incoherent states are averaged."""
    from itertools import product
    tensor = np.asarray(tensor, complex)
    ensembles = [(((1.0, state.vector),) if state.coherent else state.mixture)
                 for state in states]
    result = []
    for realization in product(*ensembles):
        value, weight = tensor, 1.0
        for item_weight, vector in reversed(realization):
            weight *= item_weight
            value = np.tensordot(value, vector, axes=([-1], [0]))
        result.append((weight, value))
    return tuple(result)


def projected_amplitude(tensor, incident, detector, isotropic):
    tensor = np.asarray(tensor, complex)
    if tensor.shape[-2:] != (3, 3):
        raise ValueError("projected amplitude requires a final (3,3) tensor")
    if incident.incoherent or detector.incoherent:
        raise ValueError("complex amplitude cannot collapse an incoherent polarization mixture")
    if isotropic:
        return (np.trace(tensor, axis1=-2, axis2=-1) / 3) * np.vdot(
            detector.vector, incident.vector)
    return np.einsum("a,...ab,b->...", detector.vector.conj(), tensor,
                     incident.vector)


def projected_strength(tensor, incident, detector, isotropic):
    tensor = np.asarray(tensor, complex)
    if isotropic:
        return isotropic_scattering_strength(tensor, incident, detector)
    inputs = ((1.0, incident.vector),) if incident.coherent else incident.mixture
    outputs = ((1.0, detector.vector),) if detector.coherent else detector.mixture
    result = np.zeros(tensor.shape[:-2], float)
    for wi, vi in inputs:
        for wo, vo in outputs:
            value = np.einsum("a,...ab,b->...", np.conjugate(vo), tensor, vi)
            result += wi * wo * np.abs(value) ** 2
    return result


def scattering_intensity(tensor, incident, detector):
    return projected_strength(tensor, incident, detector, False)


def isotropic_coherent_strength(tensor, incident, detector):
    return np.abs(projected_amplitude(tensor, incident, detector, True)) ** 2


def reduce_explicit_slots(tensor, tensor_indices, slot_vectors):
    """Contract prebound optical slots while retaining free Cartesian axes."""
    value = np.asarray(tensor, complex)
    labels = list(tensor_indices)
    for label, state in slot_vectors:
        if state is None or state.incoherent:
            raise ValueError('coherent tensor contraction needs a resolved Jones vector')
        axis = labels.index(label)
        value = np.tensordot(value, state.vector, axes=(axis, 0))
        labels.pop(axis)
    return value



def rank2_quadratic_invariants(tensor):
    """Isotropic, symmetric and antisymmetric Cartesian strengths."""
    alpha = np.asarray(tensor, complex)
    if alpha.shape[-2:] != (3, 3):
        raise ValueError("Cartesian tensor must end in 3x3 Cartesian indices")
    symmetric = (alpha + np.swapaxes(alpha, -1, -2)) / 2
    antisymmetric = (alpha - np.swapaxes(alpha, -1, -2)) / 2
    isotropic = np.real(np.einsum("...ii,...jj->...", symmetric,
                                  np.conj(symmetric))) / 9
    bs = np.real(3 * np.einsum("...ij,...ij->...", symmetric,
                               np.conj(symmetric))
                 - np.einsum("...ii,...jj->...", symmetric,
                             np.conj(symmetric))) / 2
    ba = 3 * np.real(np.einsum("...ij,...ij->...", antisymmetric,
                               np.conj(antisymmetric))) / 2
    by_role = {"isotropic": isotropic, "symmetric_anisotropy": bs,
               "antisymmetric_anisotropy": ba}
    return by_role
