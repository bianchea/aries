"""One Hessian-based electronic NPZ for Cartesian and internal coordinates."""

import numpy as np
import pytest

from aries.input_preparation import prepare_input_file
from aries.resonance_raman import ResonanceRaman


def _electronic_data():
    stretch = np.array([0.0, 0.0, -1.0, 0.0, 0.0, 1.0])
    return {
        "atomic_numbers": np.array([1, 1]),
        "coords_initial": np.array([[0.0, 0.0], [0.0, 0.0], [-0.7, 0.7]]),
        "coords_intermediate": np.array([[0.0, 0.0], [0.0, 0.0], [-0.8, 0.8]]),
        "masses": np.array([1.0, 2.0]),
        "cartesian_hessian_initial": 0.3 * np.outer(stretch, stretch),
        "cartesian_hessian_intermediate": 0.45 * np.outer(stretch, stretch),
        "gradient_initial": np.zeros(6),
        "gradient_target": np.zeros(6),
        "excitation_energy": np.array(0.12),
        "transition_dipole": np.array([1.0, 0.2, -0.1]),
        "transition_dipole_cart_derivative": np.outer([0.02, 0.01, -0.01], stretch),
        "transition_magnetic_dipole": 1j * np.array([0.03, -0.01, 0.02]),
        "transition_magnetic_dipole_cart_derivative": 1j
        * np.outer([0.004, 0.001, -0.002], stretch),
        "transition_quadrupole": np.array([0.02, -0.01, 0.015, 0.004, -0.003, 0.002]),
        "transition_quadrupole_cart_derivative": np.outer(
            np.arange(1.0, 7.0) * 0.001, stretch
        ),
    }


@pytest.mark.parametrize("optical", [False, True], ids=["rr", "rroa"])
@pytest.mark.parametrize("ht", [False, True], ids=["fc", "ht"])
def test_same_electronic_npz_runs_in_both_coordinate_systems(tmp_path, optical, ht):
    path = tmp_path / "electronic.npz"
    np.savez(path, **_electronic_data())
    states = [
        prepare_input_file(
            path, internal_coordinates=internal, ht=ht, optical_rotation=optical
        )
        for internal in (False, True)
    ]
    for state in states:
        assert state.transform.J.shape == (1, 1)  # Five rigid-body modes removed.
    np.testing.assert_allclose(
        states[0].transform.omega_initial, states[1].transform.omega_initial, rtol=1e-12
    )
    np.testing.assert_allclose(
        states[0].transform.omega_target, states[1].transform.omega_target, rtol=1e-12
    )
    assert states[0].energy_diff == pytest.approx(states[1].energy_diff)
    transitions = []
    for index, state in enumerate(states):
        with ResonanceRaman(
            do_optical_rotation=optical,
            HT=ht,
            n_iter=32,
            integration_type="exponential",
            gamma=500,
            initial_state="0",
            final_state="1",
            temperature=None,
            temperature_order=None,
            temperature_min_percentage=None,
            vibrational_progression=None,
            incident_frequency=20000.0,
            print_tensors=False,
            raman_backend="direct",
            out_filename=str(tmp_path / f"result{index}.md"),
        ) as rr:
            rr.add_state(state)
            transitions.append(rr.run()["resonance_Raman_transitions"])
    for key in ("frequency", "intensity"):
        np.testing.assert_allclose(
            transitions[0][key], transitions[1][key], rtol=1e-9, atol=1e-18
        )


def test_cartesian_npz_derives_modes_instead_of_using_cached_arrays(tmp_path):
    path = tmp_path / "electronic.npz"
    data = _electronic_data()
    np.savez(path, **data)
    expected = prepare_input_file(path, ht=True)
    data.update(
        L_initial=np.full((6, 99), np.nan),
        freqs_initial=np.full(99, np.nan),
        L_intermediate=np.full((6, 99), np.nan),
        freqs_intermediate=np.full(99, np.nan),
    )
    np.savez(path, **data)
    actual = prepare_input_file(path, ht=True)
    np.testing.assert_allclose(
        actual.transform.omega_initial, expected.transform.omega_initial
    )
    np.testing.assert_allclose(
        actual.transform.omega_target, expected.transform.omega_target
    )
    np.testing.assert_allclose(actual.transform.J, expected.transform.J)
    np.testing.assert_allclose(
        actual.properties.dipole_derivative, expected.properties.dipole_derivative
    )


@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize(
    "missing",
    [
        "cartesian_hessian_initial",
        "coords_initial",
        "transition_dipole_cart_derivative",
    ],
)
def test_both_coordinate_paths_validate_the_same_required_fields(
    tmp_path, internal, missing
):
    data = _electronic_data()
    del data[missing]
    path = tmp_path / "incomplete.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError, match=missing):
        prepare_input_file(path, ht=True, internal_coordinates=internal)


@pytest.mark.parametrize("internal", [False, True])
def test_harmonic_derivatives_cannot_replace_cartesian_electronic_derivatives(
    tmp_path, internal
):
    data = _electronic_data()
    del data["transition_dipole_cart_derivative"]
    data["transition_dipole_harmonic_derivative"] = np.zeros((3, 1))
    path = tmp_path / "modal_derivatives.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError, match="transition_dipole_cart_derivative"):
        prepare_input_file(path, ht=True, internal_coordinates=internal)


@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize("geometry", [False, True])
@pytest.mark.parametrize("gradient", [False, True])
@pytest.mark.parametrize("curvature", [False, True])
def test_optional_endpoints_match_explicit_stretch(
    tmp_path, internal, geometry, gradient, curvature
):
    """Check independent defaults, relaxation energy and the displaced minimum."""
    from aries.constants import amu_to_au

    data = _electronic_data()
    del data["gradient_initial"]
    if not geometry:
        del data["coords_intermediate"]
    if not curvature:
        del data["cartesian_hessian_intermediate"]
    if gradient:
        data["gradient_target"] = np.array([0, 0, -0.003, 0, 0, 0.003])
    else:
        del data["gradient_target"]
    path = tmp_path / "model.npz"
    np.savez(path, **data)
    state = prepare_input_file(path, internal_coordinates=internal, ht=True, optical_rotation=True)
    mass = amu_to_au * 2 / 3
    k = 0.45 if curvature else 0.3
    g = 0.003 if gradient else 0.0
    shift = (0.2 if geometry else 0.0) - g / k
    assert abs(state.transform.K[0]) == pytest.approx(abs(shift) * np.sqrt(mass), abs=1e-10)
    expected = 0.12 - g**2 / (2 * k) + (np.sqrt(k / mass) - np.sqrt(0.3 / mass)) / 2
    assert state.energy_diff == pytest.approx(expected, abs=1e-12)
    if not curvature:
        np.testing.assert_array_equal(state.transform.J, np.eye(1))
        np.testing.assert_array_equal(state.transform.omega_initial, state.transform.omega_target)

    data.setdefault("coords_intermediate", data["coords_initial"])
    data.setdefault("cartesian_hessian_intermediate", data["cartesian_hessian_initial"])
    data.setdefault("gradient_target", np.zeros(6))
    data["gradient_initial"] = np.zeros(6)
    np.savez(path, **data)
    explicit = prepare_input_file(path, internal_coordinates=internal, ht=True, optical_rotation=True)
    for name in ("dipole", "magnetic_dipole", "quadrupole"):
        np.testing.assert_allclose(getattr(state.properties, name), getattr(explicit.properties, name))
