"""Convert supported NPZ inputs into prepared vibronic states."""

from dataclasses import replace
import warnings

import numpy as np

from .transition_properties import PreparedTransitionProperties
from .vibrational.harmonic import HarmonicTransform
from .vibrational.state import PreparedVibronicState


_STANDARD_INPUT_KEYS = (
    "Duschinsky_matrix",
    "Duschinsky_vector",
    "zero_point_diff",
    "harmonic_energies_initial_state",
    "harmonic_energies_target_state",
    "transition_dipole",
    "transition_dipole_harmonic_derivative",
    "transition_magnetic_dipole",
    "transition_magnetic_dipole_derivative",
    "transition_quadrupole",
    "transition_quadrupole_derivative",
)

_ELECTRONIC_INPUT_KEYS = (
    "coords_initial",
    "masses",
    "cartesian_hessian_initial",
    "excitation_energy",
    "transition_dipole",
    "transition_magnetic_dipole",
    "transition_quadrupole",
)


def _validate_required_keys(data, required_keys, input_type):
    missing = [key for key in required_keys if key not in data]
    if missing:
        raise ValueError(f"Missing {input_type} input fields: " + ", ".join(missing))


def is_electronic_input(data):
    """Recognize raw electronic inputs, including incomplete ones for validation."""
    if all(key in data for key in _STANDARD_INPUT_KEYS):
        return False
    return any(
        key in data
        for key in (
            "coords_initial",
            "coords_intermediate",
            "cartesian_hessian_initial",
            "cartesian_hessian_intermediate",
        )
    )


def _validate_electronic_input(data, *, ht, optical_rotation):
    """Apply one electronic NPZ contract before selecting coordinates."""
    required = list(_ELECTRONIC_INPUT_KEYS)
    if not optical_rotation:
        required.remove("transition_magnetic_dipole")
        required.remove("transition_quadrupole")
    _validate_required_keys(data, required, "electronic")
    masses = np.asarray(data["masses"], dtype=float)
    if (
        masses.ndim != 1
        or masses.size == 0
        or not np.all(np.isfinite(masses))
        or np.any(masses <= 0)
    ):
        raise ValueError("masses must be a non-empty array of finite positive values")
    n_atoms = masses.size
    symbols = _symbols_from_electronic_data(data, n_atoms)
    for endpoint in ("initial", "intermediate"):
        coords = _electronic_geometry(
            data.get(f"coords_{endpoint}", data["coords_initial"]), n_atoms, f"coords_{endpoint}"
        )
        if not np.all(np.isfinite(coords)):
            raise ValueError(f"coords_{endpoint} must be finite")
        name = f"cartesian_hessian_{endpoint}"
        if endpoint == "intermediate" and name not in data:
            continue
        hessian = np.asarray(data[name], dtype=float)
        if hessian.shape != (3 * n_atoms, 3 * n_atoms) or not np.all(
            np.isfinite(hessian)
        ):
            raise ValueError(f"{name} must be a finite (3*N, 3*N) Cartesian Hessian")
    if ht:
        derivative = "transition_dipole_cart_derivative"
        if (
            optical_rotation
            and "transition_dipole_velocity" in data
            and "transition_dipole_velocity_cart_derivative" in data
        ):
            derivative = "transition_dipole_velocity_cart_derivative"
        derivatives = [(derivative, 3)]
        if optical_rotation:
            derivatives += [
                ("transition_magnetic_dipole_cart_derivative", 3),
                ("transition_quadrupole_cart_derivative", 6),
            ]
        _validate_required_keys(data, [key for key, _ in derivatives], "electronic HT")
        for key, components in derivatives:
            value = np.asarray(data[key])
            if value.shape != (components, 3 * n_atoms) or not np.all(
                np.isfinite(value)
            ):
                raise ValueError(f"{key} must be finite with shape ({components}, 3*N)")
    return symbols


def _record_defaults(state, data):
    assumptions = []
    if "coords_intermediate" not in data:
        assumptions.append("Target geometry defaults to the initial geometry.")
    if "cartesian_hessian_intermediate" not in data:
        assumptions.append("Displaced harmonic oscillator with initial frequencies and modes (J = I).")
        if state.metadata.get("source") == "internal":
            assumptions.append("Internal coordinates use the initial reference chart.")
        if "freqs_intermediate" in data or "L_intermediate" in data:
            message = "Target Hessian absent. Ignoring cached target frequencies and modes."
            warnings.warn(message, UserWarning, stacklevel=3)
            assumptions.append(message)
    if "gradient_initial" not in data:
        assumptions.append("Initial gradient assumed zero.")
    if "gradient_target" not in data and "gradient" not in data:
        assumptions.append("Target gradient assumed zero.")
    if not assumptions:
        return state
    return replace(state, metadata={**(state.metadata or {}), "assumptions": assumptions})


def prepare_electronic_state(data, *, ht, optical_rotation):
    """Prepare Cartesian modes and properties from the shared Hessian-based NPZ."""
    _validate_electronic_input(data, ht=ht, optical_rotation=optical_rotation)
    from .vibrational.normal_modes import normal_modes_from_cartesian_hessian

    masses = np.asarray(data["masses"], dtype=float)
    coords_initial = _electronic_geometry(
        data["coords_initial"], masses.size, "coords_initial"
    )
    coords_target = _electronic_geometry(
        data.get("coords_intermediate", data["coords_initial"]), masses.size, "coords_intermediate"
    )
    freqs_initial, L_initial = normal_modes_from_cartesian_hessian(
        data["cartesian_hessian_initial"], coords_initial, masses
    )
    freqs_target = L_target = None
    if "cartesian_hessian_intermediate" in data:
        freqs_target, L_target = normal_modes_from_cartesian_hessian(
            data["cartesian_hessian_intermediate"], coords_target, masses
        )

    transition_dipole = data["transition_dipole"]
    transition_dipole_cart_derivative = data.get("transition_dipole_cart_derivative")
    if optical_rotation and "transition_dipole_velocity" in data:
        transition_dipole = data["transition_dipole_velocity"]
        transition_dipole_cart_derivative = data.get(
            "transition_dipole_velocity_cart_derivative",
            transition_dipole_cart_derivative,
        )
        derivative_is_velocity = True
    else:
        derivative_is_velocity = False

    from .vibrational.cartesian import build_cartesian_vibronic_state

    state = build_cartesian_vibronic_state(
        coords_initial.T,
        coords_target.T,
        masses,
        L_initial,
        freqs_initial,
        float(data["excitation_energy"]),
        transition_dipole,
        None,
        data.get("transition_magnetic_dipole"),
        None,
        data.get("transition_quadrupole"),
        None,
        optical_activity=bool(optical_rotation),
        include_ht=bool(ht),
        gradient_initial=data.get("gradient_initial"),
        gradient_target=data.get("gradient_target", data.get("gradient")),
        L_target=L_target,
        freqs_target=freqs_target,
        freqs_in_cm=True,
        transition_dipole_cart_derivative=transition_dipole_cart_derivative,
        transition_dipole_cart_derivative_is_velocity=derivative_is_velocity,
        transition_magnetic_dipole_cart_derivative=data.get(
            "transition_magnetic_dipole_cart_derivative"
        ),
        transition_quadrupole_cart_derivative=data.get(
            "transition_quadrupole_cart_derivative"
        ),
    )
    return _record_defaults(state, data)


def _symbols_from_electronic_data(data, n_atoms):
    if "symbols" in data:
        symbols = tuple(str(value) for value in np.asarray(data["symbols"]).tolist())
    elif "atomic_numbers" in data:
        try:
            from geometric.molecule import Elements
        except ImportError as exc:
            raise ImportError(
                "Electronic atom-label conversion requires geomeTRIC; reinstall with pip install ."
            ) from exc
        numbers = np.asarray(data["atomic_numbers"], dtype=int)
        if (
            numbers.shape != (n_atoms,)
            or np.any(numbers < 1)
            or np.any(numbers >= len(Elements))
        ):
            raise ValueError(
                "atomic_numbers must contain one valid element number per atom"
            )
        symbols = tuple(Elements[int(number)] for number in numbers)
    else:
        raise ValueError(
            "Electronic input requires 'symbols' or 'atomic_numbers' in the NPZ"
        )
    if len(symbols) != n_atoms:
        raise ValueError("symbols and masses must contain the same number of atoms")
    return symbols


def _electronic_geometry(value, n_atoms, name):
    coordinates = np.asarray(value, dtype=float)
    if coordinates.shape == (3, n_atoms):
        return coordinates.T
    if coordinates.shape == (n_atoms, 3):
        return coordinates
    raise ValueError(f"{name} must contain 3 Cartesian coordinates per atom")


def prepare_internal_coordinate_state(
    data,
    *,
    ht,
    optical_rotation,
    coordinate_policy,
    reference_state,
):
    """Prepare an electronic NPZ using Cartesian Hessians and internal coordinates."""
    symbols = _validate_electronic_input(data, ht=ht, optical_rotation=optical_rotation)
    masses = np.asarray(data["masses"], dtype=float)
    n_atoms = masses.size
    from .internal_coordinates.vibronic import build_internal_vibronic_state

    state = build_internal_vibronic_state(
        symbols,
        masses,
        _electronic_geometry(data["coords_initial"], n_atoms, "coords_initial"),
        _electronic_geometry(
            data.get("coords_intermediate", data["coords_initial"]), n_atoms, "coords_intermediate"
        ),
        data["cartesian_hessian_initial"],
        data.get("cartesian_hessian_intermediate"),
        float(data["excitation_energy"]),
        data["transition_dipole"],
        gradient_initial=data.get("gradient_initial"),
        gradient_target=data.get("gradient_target", data.get("gradient")),
        transition_dipole_cart_derivative=data.get("transition_dipole_cart_derivative"),
        transition_dipole_velocity=data.get("transition_dipole_velocity"),
        transition_dipole_velocity_cart_derivative=data.get(
            "transition_dipole_velocity_cart_derivative",
            data.get("transition_dipole_cart_derivative"),
        ),
        transition_magnetic_dipole=data.get("transition_magnetic_dipole"),
        transition_magnetic_dipole_cart_derivative=data.get(
            "transition_magnetic_dipole_cart_derivative"
        ),
        transition_quadrupole=data.get("transition_quadrupole"),
        transition_quadrupole_cart_derivative=data.get(
            "transition_quadrupole_cart_derivative"
        ),
        HT=bool(ht),
        optical_activity=bool(optical_rotation),
        coordinate_policy=coordinate_policy or "conventional",
        reference_state=reference_state or "target",
    )
    return _record_defaults(state, data)


def prepare_standard_state(data):
    """Package standard harmonic arrays and transition properties."""
    _validate_required_keys(data, _STANDARD_INPUT_KEYS, "standard")
    transform = HarmonicTransform(
        data["harmonic_energies_initial_state"],
        data["harmonic_energies_target_state"],
        data["Duschinsky_matrix"],
        data["Duschinsky_vector"],
    )
    properties = PreparedTransitionProperties(
        dipole=data["transition_dipole"],
        dipole_derivative=data["transition_dipole_harmonic_derivative"],
        magnetic_dipole=data["transition_magnetic_dipole"],
        magnetic_dipole_derivative=data["transition_magnetic_dipole_derivative"],
        quadrupole=data["transition_quadrupole"],
        quadrupole_derivative=data["transition_quadrupole_derivative"],
    )
    return PreparedVibronicState(
        transform,
        properties,
        float(data["zero_point_diff"]),
        metadata={"source": "arrays"},
    )


def prepare_input_file(
    path,
    *,
    internal_coordinates=False,
    internal_coordinate_policy=None,
    internal_coordinate_reference_state=None,
    optical_rotation=False,
    ht=False,
):
    """Load and prepare one standard or electronic NPZ input."""
    with np.load(path) as data:
        use_internal = (
            internal_coordinates
            or internal_coordinate_policy is not None
            or internal_coordinate_reference_state is not None
        )
        if use_internal:
            return prepare_internal_coordinate_state(
                data,
                ht=ht,
                optical_rotation=optical_rotation,
                coordinate_policy=internal_coordinate_policy,
                reference_state=internal_coordinate_reference_state,
            )
        if is_electronic_input(data):
            return prepare_electronic_state(
                data, ht=ht, optical_rotation=optical_rotation
            )
        return prepare_standard_state(data)
