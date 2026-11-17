from importlib.util import find_spec
from typing import Optional

import numpy as np

_DIRECT_AUTO_MAX_MODES = 12
_DIRECT_TEMPORARY_MEMORY_CAP_BYTES = 512 * 1024 * 1024
_DIRECT_GENERIC_BATCH_SIZE = 128

from .constants import au_to_s, cm_1_to_au, kelvin_to_au
from .direct_moment_generator import (
    DenseMomentEvaluator,
    estimate_rolling_gaussian_moment_entries,
)
from .intermediates import (
    analyze_j_blocks,
    get_block_intermediates,
    get_intermediates,
    prepare_block_intermediate_constants,
    prepare_intermediate_constants,
)
from .integrator import DEFAULT_EPS, Integrator, _damping_values, _resolve_memory_limit_bytes
from .intensities import IntensityGetter
from .property_contractor import PropertyContractor
from .raman_reporting import print_transition_result
from .spectral_broadening import DEFAULT_HWHM_CM, DEFAULT_LINESHAPE
from .tensor_eval_settings import TensorEvalSettings
from .transition_states import normalize_transition_states
from .transition_results import (
    frequency_and_weight,
    nonzero_transition_mask,
    populate_transition_record,
    transition_dtype as make_transition_dtype,
    with_damping_coordinate,
)
from .temperature.incident_scan import build_branch_phases
from .temperature.state_enumeration import (
    enumerated_state_weight,
    generate_temperature_transition_states,
    get_temperature_initial_states,
    partition_function as harmonic_partition_function,
)
from .vibrational.state import PreparedVibronicState


_RAMAN_INVARIANT_SPECS = {"alpha": ("dipole", "dipole")}

_ROA_INVARIANT_SPECS = {
    "alpha": ("dipole", "dipole_c"),
    "G": ("dipole", "magnetic_dipole_c"),
    "G_cal": ("magnetic_dipole", "dipole_c"),
    "A": ("dipole", "quadrupole_c"),
    "A_cal": ("quadrupole", "dipole_c"),
}

_LARGE_DISPLACEMENT_THRESHOLD = 5.0
_LARGE_KINETIC_METRIC_VARIATION_THRESHOLD = 5.0


def _maximum_huang_rhys_factor(omega_initial, K):
    """Return max S=omega_initial*K**2/2 over stable modes, if any.

    HarmonicTransform stores atomic-unit frequencies and mass-weighted normal
    coordinates, so its canonical displacement K has the normalization used
    by this Huang–Rhys expression.
    """
    omega_initial = np.asarray(omega_initial, dtype=float)
    K = np.asarray(K, dtype=float)
    stable = np.flatnonzero(np.isfinite(omega_initial) & (omega_initial > 0.0))
    if stable.size == 0:
        return None
    values = 0.5 * omega_initial[stable] * K[stable] ** 2
    local_mode = int(np.argmax(values))
    return float(values[local_mode]), int(stable[local_mode])


def _kinetic_metric_distortion(minimum, maximum):
    """Return symmetric multiplicative metric distortion, or NaN if unknown."""
    minimum, maximum = float(minimum), float(maximum)
    if not np.isfinite(minimum) or not np.isfinite(maximum) or minimum <= 0.0:
        return np.nan
    return max(maximum, 1.0 / minimum)


def _format_diagnostic(value, format_spec):
    value = float(value)
    return "n/a" if not np.isfinite(value) else format(value, format_spec)


def _build_ht_derivatives(
    input_data,
    dipole_der,
    magnetic_dipole_der,
    quadrupole_der,
    do_optical_rotation,
):
    """Build Herzberg-Teller derivative tensors and return updates for input_data."""
    result = {}

    if dipole_der is None or np.asarray(dipole_der).shape == ():
        raise ValueError("HT calculation requires a transition-dipole derivative")
    dipole_der = np.asarray(dipole_der)

    result["ddip"] = np.linalg.solve(input_data["J"].T, dipole_der.T).T
    result["ddip_c"] = result["ddip"].conj()
    if do_optical_rotation:
        if magnetic_dipole_der.shape[0] != 3:
            raise ValueError("Need magnetic dipole derivative")
        result["dmdip"] = np.linalg.solve(input_data["J"].T, magnetic_dipole_der.T).T
        result["dmdip_c"] = result["dmdip"].conj()
        if quadrupole_der.shape[0] != 6:
            raise ValueError("Need magnetic quadrupole derivative")
        result["dquad"] = np.linalg.solve(input_data["J"].T, quadrupole_der.T).T
        result["dquad_c"] = result["dquad"].conj()

    return result


def _as_incident_frequency_array(incident_frequency):
    if incident_frequency is None:
        return None
    frequencies = np.asarray(incident_frequency, dtype=float)
    if frequencies.ndim == 0:
        frequencies = frequencies.reshape(1)
    else:
        frequencies = frequencies.ravel()
    if frequencies.size == 0:
        raise ValueError("incident_frequency must contain at least one value")
    if np.any(frequencies <= 0.0):
        raise ValueError("incident_frequency values must be positive")
    return frequencies


def _as_incident_detuning_array(incident_detuning):
    if incident_detuning is None:
        return None
    detunings = np.asarray(incident_detuning, dtype=float)
    if detunings.ndim == 0:
        detunings = detunings.reshape(1)
    else:
        detunings = detunings.ravel()
    if detunings.size == 0:
        raise ValueError("incident_detuning must contain at least one value")
    if not np.all(np.isfinite(detunings)):
        raise ValueError("incident_detuning values must be finite")
    return detunings


def _incident_wavelength_nm(incident_frequency_cm):
    return 1.0e7 / incident_frequency_cm


def _incident_frequency_from_wavelength_nm(incident_wavelength):
    wavelengths = np.asarray(incident_wavelength, dtype=float)
    if wavelengths.ndim == 0:
        wavelengths = wavelengths.reshape(1)
    else:
        wavelengths = wavelengths.ravel()
    if wavelengths.size == 0:
        raise ValueError("incident_wavelength must contain at least one value")
    if np.any(wavelengths <= 0.0):
        raise ValueError("incident_wavelength values must be positive")
    return 1.0e7 / wavelengths


class ResonanceRaman:
    def __init__(
        self,
        do_optical_rotation,
        n_iter,
        gamma,
        initial_state,
        final_state,
        temperature,
        temperature_order,
        temperature_min_percentage,
        vibrational_progression,
        HT,
        incident_frequency,
        print_tensors,
        raman_backend="direct",
        out_filename="output.md",
        n_threads=1,
        workers=1,
        integration_density=10.0,
        integration_eps=DEFAULT_EPS,
        tensor_eval_settings: Optional[TensorEvalSettings] = None,
        j_block_threshold: Optional[float] = None,
        incident_wavelength=None,
        incident_detuning=None,
        incident_detuning_range=None,
        source_input=None,
        integration_type="sinh",
    ) -> None:
        if raman_backend not in {"auto", "direct", "symbolic"}:
            raise ValueError("raman_backend must be one of 'auto', 'direct', or 'symbolic'")
        self.do_optical_rotation = do_optical_rotation
        self.n_iter = n_iter
        self._resolved_integration_points = 0
        self.integration_type = integration_type
        self.gamma_values = _damping_values(gamma).reshape(-1).copy()
        self.gamma = float(self.gamma_values.min())

        initial_state = [int(i) for i in initial_state.split("-")]
        final_state = [int(i) for i in final_state.split("-")]

        self.initial_state, self.final_state = normalize_transition_states(
            initial_state, final_state
        )

        self.temperature_kelvin = temperature
        self.temperature = (
            temperature * kelvin_to_au if temperature is not None else None
        )
        self.temperature_order = temperature_order
        self.temperature_min_percentage = temperature_min_percentage
        self.vibrational_progression = vibrational_progression
        self.HT = HT
        if incident_wavelength is not None:
            if incident_frequency is not None:
                raise ValueError(
                    "Use either incident_frequency or incident_wavelength, not both."
                )
            incident_frequency = _incident_frequency_from_wavelength_nm(
                incident_wavelength
            )
        if incident_detuning is not None:
            if incident_detuning_range is not None:
                raise ValueError(
                    "Use either incident_detuning or incident_detuning_range, not both."
                )
            if incident_frequency is not None:
                raise ValueError(
                    "Use either incident_frequency or incident_detuning, not both."
                )
        elif incident_detuning_range is not None:
            if incident_frequency is not None:
                raise ValueError(
                    "Use either incident_frequency or incident_detuning, not both."
                )
            start, stop, step = incident_detuning_range
            incident_detuning = np.arange(float(start), float(stop), float(step))
        if incident_detuning is not None:
            detunings = _as_incident_detuning_array(incident_detuning)
        else:
            detunings = None
        incident_frequencies = _as_incident_frequency_array(incident_frequency)
        self.incident_frequency = (
            None
            if incident_frequencies is None
            else (
                float(incident_frequencies[0])
                if len(incident_frequencies) == 1
                else incident_frequencies.copy()
            )
        )
        self._incident_frequency_was_explicit = incident_frequencies is not None
        self._incident_frequency_scan_au = (
            incident_frequencies * cm_1_to_au
            if incident_frequencies is not None
            else None
        )
        self._incident_detuning_cm = detunings
        self.source_input = source_input
        self._incident_frequency_au = (
            float(self._incident_frequency_scan_au[0])
            if self._incident_frequency_scan_au is not None
            else None
        )
        self.selected_state_partition_function = None
        self.full_harmonic_partition_function = None
        self.retained_population_fraction = None
        self.retained_occupation_class_count = 0
        self.vibrational_progression_partition_function = None

        if self.temperature_min_percentage is not None and not (
            0.0 < self.temperature_min_percentage <= 100.0
        ):
            raise ValueError(
                "temperature_min_percentage must be greater than 0 and at most 100"
            )

        self.print_tensors = print_tensors
        self.raman_backend = raman_backend
        self.workers = int(workers)
        if self.workers < 1:
            raise ValueError("workers must be at least 1")
        self._direct_executor = None
        self._symbolic_equation_cache = {}
        self._warnings = {}
        self._report_written = False
        self._tensor_report_lines = []
        self.harmonic_diagnostics = []
        self.out_file = open(out_filename, "w")
        self.out_file.write("# ARIES resonance Raman calculation\n\n")
        self.n_threads = n_threads
        self.integration_density = float(integration_density)
        self.integration_eps = float(integration_eps)
        if self.integration_density <= 0.0:
            raise ValueError("integration_density must be positive")
        if not (0.0 < self.integration_eps < 1.0):
            raise ValueError("integration_eps must be in the interval (0, 1)")
        self.tensor_eval_settings = tensor_eval_settings
        self.all_input_data = []
        self.state_metadata = []
        self.j_block_threshold = j_block_threshold
    def print(self, *args):
        self.out_file.write("".join(map(str, args)) + "\n")

    def _capture_tensor_report(self, *args):
        self._tensor_report_lines.append("".join(map(str, args)))

    def add_warning(self, code, title, message):
        """Register one report warning, retaining its first occurrence."""
        self._warnings.setdefault(code, (title, message))

    def _print_warnings(self):
        if not self._warnings:
            return
        self.print("")
        self.print("## Warnings")
        for title, message in self._warnings.values():
            self.print("")
            self.print(f"### [Warning] {title}")
            self.print(message)

    def _harmonic_diagnostic_line(self, transform):
        result = _maximum_huang_rhys_factor(transform.omega_initial, transform.K)
        if result is None:
            return "Maximum Huang–Rhys factor:          n/a"
        maximum, mode = result
        warned = maximum >= _LARGE_DISPLACEMENT_THRESHOLD
        suffix = " [Warning]" if warned else ""
        if warned:
            self.add_warning(
                "large_displacement",
                "Large vibrational displacement",
                f"The maximum Huang–Rhys factor is S = {maximum:.3f} for mode {mode + 1}. "
                "Strong displacement can make higher vibrational excitations important, "
                "so results based on a purely harmonic description should be interpreted with care.",
            )
        return (
            f"Maximum Huang–Rhys factor:          "
            f"{maximum:.3f} (mode {mode + 1}){suffix}"
        )

    def _report_state_diagnostics(self, state):
        """Print the same producer-independent diagnostics for every state."""
        diagnostics = state.diagnostics
        minimum = diagnostics.minimum_metric_eigenvalue
        maximum = diagnostics.maximum_metric_eigenvalue
        displacement = diagnostics.maximum_geometry_displacement
        gradient = diagnostics.maximum_gradient

        huang_rhys_line = self._harmonic_diagnostic_line(state.transform)

        distortion = _kinetic_metric_distortion(minimum, maximum)
        metric_warned = bool(
            distortion >= _LARGE_KINETIC_METRIC_VARIATION_THRESHOLD
        )
        self.print(
            "Maximum geometry displacement:      "
            f"{_format_diagnostic(displacement, '.6e')} bohr"
        )
        self.print(
            "Maximum Cartesian gradient:         "
            f"{_format_diagnostic(gradient, '.6e')} Eh/bohr"
        )
        if np.isfinite(minimum) and np.isfinite(maximum):
            metric_range = f"{minimum:.3f} - {maximum:.3f}"
        else:
            metric_range = "n/a"
        suffix = " [Warning]" if metric_warned else ""
        self.print(f"Kinetic metric eigenvalue range:    {metric_range}{suffix}")
        if metric_warned:
            self.add_warning(
                "large_kinetic_metric_variation",
                "Large kinetic-metric variation",
                f"The normalized kinetic-metric eigenvalues range from {minimum:.3f} to "
                f"{maximum:.3f} along the coordinate path. This corresponds to a "
                "multiplicative variation greater than or equal to a factor of five "
                "relative to the reference metric. The frozen harmonic coordinate "
                "description is strongly geometry dependent and should be interpreted with care.",
            )
        self.print(huang_rhys_line)

    def _make_integrator(self, n_points=None, *, tensor_eval_settings=None):
        return Integrator(
            self.integration_type,
            self.n_iter if n_points is None else n_points,
            C=self.integration_density,
            eps=self.integration_eps,
            workers=self.workers,
            tensor_eval_settings=tensor_eval_settings,
        )

    def close(self):
        if self._direct_executor is not None:
            self._direct_executor.shutdown(wait=True)
            self._direct_executor = None
        if self.out_file.closed:
            return
        try:
            if not self._report_written:
                self._print_warnings()
        finally:
            self.out_file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def add_state(self, state):
        """Ingest one fully prepared, source-independent vibronic state."""
        if not isinstance(state, PreparedVibronicState):
            raise TypeError("state must be a PreparedVibronicState")
        transform = state.transform
        properties = state.properties
        omega_initial = self._absolute_frequencies_with_warning(
            transform.omega_initial, "initial"
        )
        omega_target = self._absolute_frequencies_with_warning(
            transform.omega_target, "target"
        )

        input_data = self._base_input_data(
            transform.J, transform.K, omega_initial, omega_target, properties.dipole
        )
        input_data["harmonic_transform"] = transform
        self._add_optical_rotation_moments(
            input_data, properties.magnetic_dipole, properties.quadrupole
        )
        self._add_ht_derivatives(
            input_data,
            properties.dipole_derivative,
            properties.magnetic_dipole_derivative,
            properties.quadrupole_derivative,
        )
        self._add_temperature_weights(input_data)
        input_data["energy_diff_base"] = state.energy_diff - 0.5 * sum(
            input_data["omega_target"]
        )
        self._set_incident_frequency(input_data, state.energy_diff)
        input_data["energy_diff"] = (
            input_data["energy_diff_base"] - input_data["incident_frequency_au"]
        )
        input_data["j_blocks"] = self._init_blocks(input_data)

        self.all_input_data.append(input_data)
        self.state_metadata.append(dict(state.metadata or {}))
        self.harmonic_diagnostics.append(state.diagnostics)
        self._report_state_diagnostics(state)

    def _init_blocks(self, input_data):
        if self.j_block_threshold is None or self.j_block_threshold <= 0:
            return None
        J = input_data["J"]
        blocks = analyze_j_blocks(J, threshold=self.j_block_threshold)
        if len(blocks) == 1 and len(blocks[0]) == J.shape[0]:
            return None
        sizes = [len(b) for b in blocks]
        self.print(f" - J block decomposition: {len(blocks)} blocks, "
                   f"sizes={sorted(sizes, reverse=True)[:10]}...")
        return blocks

    @staticmethod
    def _prepare_intermediate_constants(input_data):
        blocks = input_data.get("j_blocks")
        if blocks is not None:
            return blocks, prepare_block_intermediate_constants(
                input_data["omega_initial"],
                input_data["omega_target"],
                input_data["J"],
                input_data["K"],
                blocks,
            )
        return None, prepare_intermediate_constants(
            input_data["omega_initial"],
            input_data["omega_target"],
            input_data["J"],
            input_data["K"],
        )

    def _absolute_frequencies_with_warning(self, frequencies, state_label):
        if frequencies.min() >= 0.0:
            return frequencies

        self.print(
            f"Negative vibrational frequencies in the {state_label} state; "
            "using absolute values [Warning]"
        )
        self.add_warning(
            f"negative_frequencies_{len(self.all_input_data)}_{state_label}",
            "Imaginary harmonic frequencies",
            f"The {state_label} harmonic model contains a signed frequency of "
            f"{frequencies.min() / cm_1_to_au:.2f} cm⁻¹. The spectroscopy backend "
            "uses absolute frequency magnitudes for its vibrational energy factors; "
            "the producer's signed curvature was retained when recentering the model.",
        )
        return abs(frequencies)

    def _base_input_data(
        self,
        Duschinsky_matrix,
        Duschinsky_vector,
        harmonic_energies_initial_state,
        harmonic_energies_target_state,
        transition_dipole,
    ):
        return {
            "omega_initial": harmonic_energies_initial_state,
            "omega_target": harmonic_energies_target_state,
            "J": Duschinsky_matrix,
            "K": Duschinsky_vector,
            "dip": transition_dipole,
            "dip_c": transition_dipole.conj(),
            "gamma": self.gamma * cm_1_to_au,
            "phase": 0.0,
            "sqrt_omega_s0": harmonic_energies_initial_state ** 0.5,
        }

    def _add_optical_rotation_moments(
        self, input_data, transition_magnetic_dipole, transition_quadrupole
    ):
        if not self.do_optical_rotation:
            return

        if transition_magnetic_dipole.shape[0] != 3:
            raise ValueError("Need magnetic dipole")
        input_data["mdip"] = transition_magnetic_dipole
        input_data["mdip_c"] = transition_magnetic_dipole.conj()

        if transition_quadrupole.shape[0] != 6:
            raise ValueError("Need magnetic quadrupole")
        input_data["quad"] = transition_quadrupole
        input_data["quad_c"] = transition_quadrupole.conj()

    def _add_ht_derivatives(
        self,
        input_data,
        transition_dipole_harmonic_derivative,
        transition_magnetic_dipole_derivative,
        transition_quadrupole_derivative,
    ):
        if not self.HT:
            return

        ht_derivatives = _build_ht_derivatives(
            input_data,
            transition_dipole_harmonic_derivative,
            transition_magnetic_dipole_derivative,
            transition_quadrupole_derivative,
            do_optical_rotation=self.do_optical_rotation,
        )
        input_data.update(ht_derivatives)

    def _add_temperature_weights(self, input_data):
        if self.temperature is None:
            return

        if self.temperature_kelvin == 0:
            input_data["boltzmann_weights"] = np.zeros_like(input_data["omega_initial"])
            return

        if self.temperature_kelvin < 50:
            raise ValueError("Temperature too low, not tested")
        input_data["boltzmann_weights"] = np.exp(
            -input_data["omega_initial"] / self.temperature
        )

    def _set_incident_frequency(self, input_data, zero_point_diff):
        input_data["model E00"] = float(zero_point_diff)
        self.print(
            f" - Zero point energy difference: {zero_point_diff / cm_1_to_au:8.2f} cm⁻¹"
        )

        if self._incident_detuning_cm is not None:
            detunings_au = self._incident_detuning_cm * cm_1_to_au
            if not self.all_input_data:
                self._incident_frequency_scan_au = zero_point_diff + detunings_au
                self._incident_frequency_au = float(
                    self._incident_frequency_scan_au[0]
                )
            input_data["incident_frequency_au"] = self._incident_frequency_au
            self.print(
                f" - Incident frequency:           {input_data['incident_frequency_au'] / cm_1_to_au:8.2f} cm⁻¹"
                f" (E00 + {self._incident_detuning_cm.tolist()} cm⁻¹ detuning)"
            )
            return

        if not self._incident_frequency_was_explicit:
            if self.all_input_data:
                if (
                    not self.do_optical_rotation
                    and not np.isclose(self._incident_frequency_au, zero_point_diff)
                ):
                    raise ValueError(
                        "Multiple input states require an explicit incident_frequency; "
                        "otherwise the result depends on input order."
                    )
            else:
                self.print(
                    "**Note**: No incident frequency provided, setting to the difference between the zero point energies"
                )
                self._incident_frequency_au = zero_point_diff
                self._incident_frequency_scan_au = np.array([zero_point_diff])

        input_data["incident_frequency_au"] = self._incident_frequency_au
        self.print(
            f" - Incident frequency:           {input_data['incident_frequency_au'] / cm_1_to_au:8.2f} cm⁻¹"
        )

    def _active_incident_frequencies(self):
        if self._incident_frequency_scan_au is not None:
            return self._incident_frequency_scan_au
        if self._incident_frequency_au is None:
            raise ValueError("No incident frequency available; cook input data first.")
        return np.array([self._incident_frequency_au])

    def _set_active_incident_frequency(self, incident_frequency_au):
        self._incident_frequency_au = float(incident_frequency_au)
        for input_data in self.all_input_data:
            if "energy_diff_base" not in input_data:
                old_incident = input_data.get("incident_frequency_au")
                if old_incident is None or "energy_diff" not in input_data:
                    continue
                input_data["energy_diff_base"] = input_data["energy_diff"] + old_incident
            input_data["incident_frequency_au"] = self._incident_frequency_au
            input_data["energy_diff"] = (
                input_data["energy_diff_base"] - self._incident_frequency_au
            )

    def _run_current_incident_frequency(self, max_modes):
        if (
            self.vibrational_progression is not None
            and self._uses_temperature_state_enumeration()
        ):
            raise ValueError(
                "Please define either vibrational_progression or temperature state enumeration, not both"
            )
        if self.vibrational_progression is not None:
            return self.vibrational_progression_loop(max_modes)
        if self._uses_temperature_state_enumeration():
            if self.temperature is None:
                raise ValueError(
                    "Please define a temperature when using temperature_order or temperature_min_percentage"
                )
            self.print(
                "**Note**: temperature state enumeration is enabled; "
                "initial_state and final_state define the transition pattern"
            )
            if self.temperature_order is not None:
                self.print(f"**Note**: temperature_order = {self.temperature_order}")
            if self.temperature_min_percentage is not None:
                self.print(
                    "**Note**: minimum class population = "
                    f"{self.temperature_min_percentage:.4g}% of the ground state"
                )
            return self.temperature_loop(max_modes)
        return self.get_transitions(self.initial_state, self.final_state, max_modes)

    def _uses_direct_backend(self, n_vib):
        if self.raman_backend == "auto":
            return find_spec("symengine") is None or (
                not self.do_optical_rotation and n_vib <= _DIRECT_AUTO_MAX_MODES
            )
        return self.raman_backend == "direct"

    def _uses_temperature_state_enumeration(self):
        return (
            self.temperature_order is not None
            or self.temperature_min_percentage is not None
        )

    def electronic_time_grid(self, input_data, integrator):
        """One grid planned for every Γ, with gamma_min reference weights."""
        if self.gamma_values.size == 1:
            return integrator.build_time_grid(input_data)
        times, weights = integrator.build_time_grid(
            dict(input_data, gamma=self.gamma_values * cm_1_to_au)
        )
        return times, weights[int(np.argmin(self.gamma_values))]

    def damping_scan_metadata(self, incident_frequencies):
        """Channels are Γ-major, laser-minor; single-Γ shapes are unchanged."""
        metadata = {
            "gamma_cm": (
                self.gamma if self.gamma_values.size == 1
                else np.repeat(self.gamma_values, len(incident_frequencies))
            ),
            "gamma_values_cm": self.gamma_values.copy(),
            "gamma_reference_cm": self.gamma,
            "gamma_points": self.gamma_values.size,
            "gamma_scan_optimized": self.gamma_values.size > 1,
            "scan_shape": np.array([self.gamma_values.size, len(incident_frequencies)]),
            "scan_axis_order": "gamma-major, incident-frequency-minor",
        }
        if self.gamma_values.size > 1:
            incident_cm = np.tile(incident_frequencies / cm_1_to_au, self.gamma_values.size)
            metadata.update(
                incident_frequency=incident_cm, incident_wavelength=1.0e7 / incident_cm,
            )
        return metadata

    def _can_use_direct_incident_scan(self, incident_frequencies):
        if self.do_optical_rotation:
            return False
        if len(incident_frequencies) <= 1:
            return False
        if (
            self.vibrational_progression is not None
            or self._uses_temperature_state_enumeration()
        ):
            return False
        n_vib = self.all_input_data[0]["omega_initial"].shape[0]
        return self._uses_direct_backend(n_vib)

    def run(self):
        max_modes = self.get_max_transition_modes()
        incident_frequencies = self._active_incident_frequencies()

        if self._can_use_direct_incident_scan(incident_frequencies):
            transitions = self.get_transitions_direct_moment_incident_scan(
                self.initial_state,
                self.final_state,
                max_modes,
                incident_frequencies,
            )
            if self.gamma_values.size > 1:
                transitions = transitions[np.argsort(transitions["scan_index"], kind="stable")]
            return {
                "resonance_Raman_transitions": transitions[
                    nonzero_transition_mask(transitions)
                ],
                **self.damping_scan_metadata(incident_frequencies),
            }

        transition_batches = []

        for fi, incident_frequency in enumerate(incident_frequencies):
            self._set_active_incident_frequency(incident_frequency)
            if len(incident_frequencies) > 1:
                incident_frequency_cm = incident_frequency / cm_1_to_au
                self.print(
                    "## Incident frequency scan point: "
                    f"{incident_frequency_cm:.8f} cm⁻¹ "
                    f"({_incident_wavelength_nm(incident_frequency_cm):.8f} nm)"
                )
            records = self._run_current_incident_frequency(max_modes)
            if self.gamma_values.size > 1:
                records["scan_index"] = records["scan_index"] * incident_frequencies.size + fi
            transition_batches.append(records)

        transitions = (
            np.concatenate(transition_batches)
            if len(transition_batches) > 1
            else transition_batches[0]
        )
        if self.gamma_values.size > 1:
            transitions = transitions[np.argsort(transitions["scan_index"], kind="stable")]

        return {
            "resonance_Raman_transitions": transitions[
                nonzero_transition_mask(transitions)
            ],
            **self.damping_scan_metadata(incident_frequencies),
        }

    def get_max_transition_modes(self):
        if self.vibrational_progression is not None:
            return 1

        if self._uses_temperature_state_enumeration():
            max_modes = 0
            transition = tuple(
                final_quanta - initial_quanta
                for initial_quanta, final_quanta in zip(
                    self.initial_state, self.final_state
                )
                if final_quanta != initial_quanta
            )
            n_vib = len(self.all_input_data[0]["omega_initial"])
            states = get_temperature_initial_states(
                self.temperature_order,
                self.temperature_min_percentage,
                self.temperature,
                self.all_input_data[0]["omega_initial"],
            )
            for initial_state in states:
                for actual_initial, actual_final in generate_temperature_transition_states(
                    initial_state, transition
                ):
                    if len(actual_initial) > n_vib:
                        continue
                    max_modes = max(
                        max_modes, len(actual_initial), len(actual_final)
                    )
            return max_modes

        return max(len(self.initial_state), len(self.final_state))

    def temperature_loop(self, max_modes):
        transition = tuple(
            final_quanta - initial_quanta
            for initial_quanta, final_quanta in zip(
                self.initial_state, self.final_state
            )
            if final_quanta != initial_quanta
        )

        partition_function = 0.0
        transitions = []
        n_vib = len(self.all_input_data[0]["omega_initial"])
        initial_states = get_temperature_initial_states(
            self.temperature_order,
            self.temperature_min_percentage,
            self.temperature,
            self.all_input_data[0]["omega_initial"],
        )
        for initial_state_ in initial_states:
            state_pairs = generate_temperature_transition_states(
                initial_state_, transition
            )
            for initial_state, final_state in state_pairs:
                if len(initial_state) > n_vib:
                    continue
                t = self.get_transitions(initial_state, final_state, max_modes)
                transitions.append(t[nonzero_transition_mask(t)])
            if len(initial_state_) <= n_vib:
                partition_function += enumerated_state_weight(
                    initial_state_, self.all_input_data[0]["boltzmann_weights"]
                )

        if not np.isfinite(partition_function) or partition_function <= 0.0:
            raise ValueError("selected-state partition function must be positive and finite")

        if transitions:
            transitions = np.concatenate(transitions)
        else:
            transitions = np.empty(0, dtype=make_transition_dtype(max_modes))
        transitions["weight"] /= partition_function

        total_partition_function = harmonic_partition_function(
            self.all_input_data[0]["omega_initial"], self.temperature
        )
        self.selected_state_partition_function = float(partition_function)
        self.full_harmonic_partition_function = float(total_partition_function)
        self.retained_population_fraction = float(
            partition_function / total_partition_function
        )
        self.retained_occupation_class_count = len(initial_states)
        return transitions


    def run_temperature(
        self,
        *,
        temperature_method,
        cauchy_points=32,
        cauchy_radius=None,
        fourier_points=512,
        fourier_step_fs=2.0,
        fourier_eta_fraction=0.05,
        fourier_eta_fs=None,
        spectrum_lineshape=DEFAULT_LINESHAPE,
        spectrum_hwhm_cm=DEFAULT_HWHM_CM,
        fourier_backend="auto",
        fourier_grid="positive",
        workers=1,
        fourier_pair_weight_cutoff=0.0,
        use_effective_independent_mode_frequencies=False,
        allow_independent_mode_approximation=False,
        offdiagonal_coupling_warning_threshold=0.1,
    ):
        """Evaluate a canonical Cauchy or Fourier temperature request."""

        from .temperature import TemperatureOptions, run_temperature

        return run_temperature(
            self,
            TemperatureOptions(
                method=temperature_method,
                cauchy_points=cauchy_points,
                cauchy_radius=cauchy_radius,
                fourier_points=fourier_points,
                fourier_step_fs=fourier_step_fs,
                eta_fraction=fourier_eta_fraction,
                eta_fs=fourier_eta_fs,
                spectrum_lineshape=spectrum_lineshape,
                spectrum_hwhm_cm=spectrum_hwhm_cm,
                backend=fourier_backend,
                grid=fourier_grid,
                workers=workers,
                pair_weight_cutoff=fourier_pair_weight_cutoff,
                use_effective_independent_mode_frequencies=use_effective_independent_mode_frequencies,
                allow_independent_mode_approximation=allow_independent_mode_approximation,
                offdiagonal_coupling_warning_threshold=offdiagonal_coupling_warning_threshold,
            ),
        )


    def vibrational_progression_loop(self, max_modes):
        partition_function = np.zeros(len(self.all_input_data[0]["omega_initial"]))
        transitions = []
        for initial_state in range(self.vibrational_progression):
            final_state = (initial_state + 1,)
            initial_state = (initial_state,)

            t = self.get_transitions(initial_state, final_state, max_modes)
            transitions.append(t)

            if self.temperature is not None:
                if initial_state[0] == 0:
                    partition_function += 1.0
                else:
                    partition_function += (
                        self.all_input_data[0]["boltzmann_weights"] ** initial_state[0]
                    )

        transitions = np.vstack(transitions)

        if self.temperature is not None:
            transitions["weight"] /= partition_function[transitions["mode_indices"][..., 0]]

            total_partition_function = harmonic_partition_function(
                self.all_input_data[0]["omega_initial"], self.temperature
            )
            self.vibrational_progression_partition_function = np.asarray(
                partition_function, dtype=float
            )
            self.full_harmonic_partition_function = float(total_partition_function)
            self.print(f"Total partition function: {total_partition_function:.4e}")

        return transitions.ravel()

    def _invariant_specs(self):
        if self.do_optical_rotation:
            return _ROA_INVARIANT_SPECS
        return _RAMAN_INVARIANT_SPECS

    def _integrate_equation(self, integrator, equation):
        total = 0
        for input_data in self.all_input_data:
            data = (
                input_data if self.gamma_values.size == 1
                else dict(input_data, gamma=self.gamma_values * cm_1_to_au)
            )
            total += integrator.integrate(equation, data)
        self._resolved_integration_points = max(
            self._resolved_integration_points, int(integrator.n_points)
        )
        return total

    def _evaluate_invariants(self, initial_state, final_state):
        integrator = self._make_integrator(
            tensor_eval_settings=self.tensor_eval_settings,
        )
        contractor = PropertyContractor(
            initial_state,
            final_state,
            self.n_threads,
            cache=self._symbolic_equation_cache,
        )
        invariants = {}

        for name, (property_a, property_b) in self._invariant_specs().items():
            equation = contractor.get_equation(
                property_a, property_b, include_ht=self.HT
            )

            invariants[name] = self._integrate_equation(integrator, equation)

        return invariants

    def get_transitions(self, initial_state, final_state, max_modes):
        n_vib = self.all_input_data[0]["omega_initial"].shape[0]
        use_direct = self._uses_direct_backend(n_vib)
        if use_direct:
            return self.get_transitions_direct_moment(
                initial_state,
                final_state,
                max_modes,
            )

        invariants = self._evaluate_invariants(initial_state, final_state)

        if self.gamma_values.size > 1:
            batches = []
            for index, gamma in enumerate(self.gamma_values):
                if self.print_tensors:
                    self._capture_tensor_report(
                        f"### Electronic damping Γ = {gamma:g} cm⁻¹; "
                        f"incident = {self._incident_frequency_au / cm_1_to_au:.8g} cm⁻¹"
                    )
                batches.append(with_damping_coordinate(
                    self.construct_transitions(
                        {key: value[index] for key, value in invariants.items()},
                        initial_state, final_state, max_modes,
                    ), gamma, index,
                ))
            return np.concatenate(batches)
        transitions = self.construct_transitions(invariants, initial_state, final_state, max_modes)

        return transitions

    def _iter_unique_transition_assignments(
        self, initial_state, final_state, extra_shape
    ):
        already_printed = set()
        for trans_indices in np.ndindex(extra_shape):
            if len(set(trans_indices)) != len(trans_indices):
                continue

            trans_indices_spec = tuple(
                sorted(
                    (t, initial_state[i], final_state[i])
                    for i, t in enumerate(trans_indices)
                )
            )
            if trans_indices_spec in already_printed:
                continue
            already_printed.add(trans_indices_spec)
            yield trans_indices

    @staticmethod
    def _direct_required_chunk_data(base_data, n_vib, chunk_len):
        chunk_data = base_data.copy()
        chunk_data["identity"] = np.ones_like(base_data["K"])
        chunk_data["prefactor"] = np.zeros((chunk_len,), dtype=np.complex128)
        chunk_data["eta"] = np.zeros((n_vib, chunk_len), dtype=np.complex128)
        chunk_data["exp_omega"] = np.zeros((n_vib, chunk_len), dtype=np.complex128)
        chunk_data["D_inv"] = np.zeros((n_vib, n_vib, chunk_len), dtype=np.complex128)
        chunk_data["C_inv"] = np.zeros((n_vib, n_vib, chunk_len), dtype=np.complex128)
        return chunk_data


    @staticmethod
    def _direct_temporary_budget_bytes(integrator):
        budget = _resolve_memory_limit_bytes(integrator.memory_limit)
        if budget is None:
            return _DIRECT_TEMPORARY_MEMORY_CAP_BYTES
        return max(1, min(budget, _DIRECT_TEMPORARY_MEMORY_CAP_BYTES))

    def _direct_time_chunk_size(self, n_vib, integrator, initial_state, final_state, assignment_count):
        worker_count = min(self.workers, max(1, assignment_count))
        assignments_per_worker = (assignment_count + worker_count - 1) // worker_count
        base_chunk_size = max(
            1, integrator._estimate_chunk_size(n_vib) // worker_count
        )
        if not self.HT:
            return base_chunk_size

        budget = self._direct_temporary_budget_bytes(integrator)
        assignment_batch = min(
            _DIRECT_GENERIC_BATCH_SIZE, max(1, assignments_per_worker)
        )
        active_orders = tuple(
            order
            for initial_order, final_order in zip(initial_state, final_state)
            for order in (initial_order, final_order)
            if order > 0
        )
        rolling_moment_entries = estimate_rolling_gaussian_moment_entries(
            active_orders
        )
        entries_per_assignment_time = rolling_moment_entries + 64 * n_vib
        temporary_bytes_per_time = (
            entries_per_assignment_time
            * assignment_batch
            * np.dtype(np.complex128).itemsize
            * worker_count
        )
        direct_chunk_size = max(
            1, int(budget // max(1, temporary_bytes_per_time))
        )
        return max(1, min(base_chunk_size, direct_chunk_size))

    def _get_direct_executor(self, worker_count):
        if worker_count <= 1:
            return None
        if self._direct_executor is None:
            from concurrent.futures import ThreadPoolExecutor

            self._direct_executor = ThreadPoolExecutor(
                max_workers=self.workers
            )
        return self._direct_executor

    def _evaluate_direct_assignment_chunk(
        self, chunk_data, initial_state, final_state, assignments, *, integrate_time=True
    ):
        if self.do_optical_rotation:
            pairs = {
                "alpha": ("dip", "dip_c", "ddip", "ddip_c"),
                "G": ("dip", "mdip_c", "ddip", "dmdip_c"),
                "G_cal": ("mdip", "dip_c", "dmdip", "ddip_c"),
                "A": ("dip", "quad_c", "ddip", "dquad_c"),
                "A_cal": ("quad", "dip_c", "dquad", "ddip_c"),
            }
            return {
                name: self._evaluate_direct_property_pair(
                    chunk_data,
                    initial_state,
                    final_state,
                    assignments,
                    *keys,
                    integrate_time=integrate_time,
                )
                for name, keys in pairs.items()
            }
        return DenseMomentEvaluator(chunk_data).evaluate_assignments(
            initial_state,
            final_state,
            assignments,
            do_HT=self.HT,
            batch_size=_DIRECT_GENERIC_BATCH_SIZE,
            integrate_time=integrate_time,
        )

    def _integrate_direct_moment_assignments(
        self,
        assignments,
        initial_state,
        final_state,
        input_data,
        integrator,
    ):
        n_vib = len(input_data["omega_initial"])
        assignment_array = np.asarray(assignments, dtype=int)
        if assignment_array.ndim == 1:
            assignment_array = assignment_array[:, np.newaxis]
        worker_count = min(self.workers, max(1, len(assignments)))
        assignment_chunks = list(np.array_split(assignment_array, worker_count))
        executor = self._get_direct_executor(worker_count)
        times, weights = self.electronic_time_grid(input_data, integrator)
        self._resolved_integration_points = max(
            self._resolved_integration_points, int(times.size)
        )
        chunk_size = self._direct_time_chunk_size(
            n_vib,
            integrator,
            initial_state,
            final_state,
            len(assignments),
        )
        gamma_shape = (self.gamma_values.size,) if self.gamma_values.size > 1 else ()
        if self.do_optical_rotation:
            shapes = {"alpha": (3, 3), "G": (3, 3), "G_cal": (3, 3), "A": (3, 6), "A_cal": (6, 3)}
            accumulators = {name: {idx: np.zeros(gamma_shape + shape, complex) for idx in assignments} for name, shape in shapes.items()}
        else:
            accumulators = {idx: np.zeros(gamma_shape + (3, 3), complex) for idx in assignments}
        blocks, intermediate_constants = self._prepare_intermediate_constants(
            input_data
        )

        phase = 0.0
        for chunk_start in range(0, integrator.n_points, chunk_size):
            chunk_end = min(chunk_start + chunk_size, integrator.n_points)
            chunk_len = chunk_end - chunk_start
            chunk_data = self._direct_required_chunk_data(input_data, n_vib, chunk_len)

            for local_i in range(chunk_len):
                i = chunk_start + local_i
                time = times[i]
                weight = weights[i]
                if blocks is not None:
                    prefactor, eta, D_inv, C_inv, phase = get_block_intermediates(
                        input_data["omega_initial"],
                        input_data["omega_target"],
                        input_data["energy_diff"],
                        input_data["gamma"],
                        input_data["J"],
                        input_data["K"],
                        time,
                        phase,
                        blocks,
                        intermediate_constants,
                    )
                else:
                    prefactor, eta, D_inv, C_inv, phase = get_intermediates(
                        input_data["omega_initial"],
                        input_data["omega_target"],
                        input_data["energy_diff"],
                        input_data["gamma"],
                        input_data["J"],
                        input_data["K"],
                        time,
                        phase,
                        intermediate_constants,
                    )
                chunk_data["prefactor"][local_i] = weight * prefactor
                chunk_data["eta"][:, local_i] = eta
                chunk_data["exp_omega"][:, local_i] = np.exp(
                    1j * input_data["omega_initial"] * time
                )
                chunk_data["D_inv"][:, :, local_i] = D_inv
                chunk_data["C_inv"][:, :, local_i] = C_inv

            if executor is None:
                partial_batches = [
                    self._evaluate_direct_assignment_chunk(
                        chunk_data,
                        initial_state,
                        final_state,
                        assignment_chunks[0],
                        integrate_time=not bool(gamma_shape),
                    )
                ]
            else:
                futures = [
                    executor.submit(
                        self._evaluate_direct_assignment_chunk,
                        chunk_data,
                        initial_state,
                        final_state,
                        assignment_chunk,
                        integrate_time=not bool(gamma_shape),
                    )
                    for assignment_chunk in assignment_chunks
                ]
                partial_batches = [future.result() for future in futures]

            if gamma_shape:
                attenuation = np.exp(
                    -(self.gamma_values[:, None] - self.gamma) * cm_1_to_au
                    * times[None, chunk_start:chunk_end]
                )
            for assignment_chunk, partial in zip(assignment_chunks, partial_batches):
                if gamma_shape:
                    if self.do_optical_rotation:
                        partial = {
                            key: np.einsum("xyat,gt->gxya", value, attenuation, optimize=True)
                            for key, value in partial.items()
                        }
                    else:
                        partial = np.einsum("xyat,gt->gxya", partial, attenuation, optimize=True)
                if self.do_optical_rotation:
                    for name, batch in partial.items():
                        for ai, idx in enumerate(assignment_chunk):
                            accumulators[name][tuple(idx)] += batch[..., ai]
                else:
                    for ai, idx in enumerate(assignment_chunk):
                        accumulators[tuple(idx)] += partial[..., ai]

        return accumulators

    def _evaluate_direct_property_pair(
        self, data, initial_state, final_state, assignments,
        left_key, right_key, dleft_key, dright_key,
        *, integrate_time=True,
    ):
        left = np.asarray(data[left_key], complex)
        right = np.asarray(data[right_key], complex)
        n_modes = len(data["omega_initial"])
        dleft = np.asarray(data.get(dleft_key, np.zeros((left.size, n_modes))), complex)
        dright = np.asarray(data.get(dright_key, np.zeros((right.size, n_modes))), complex)
        shape = (left.size, right.size, len(assignments))
        if not integrate_time:
            shape += (len(data["prefactor"]),)
        result = np.zeros(shape, complex)
        for x in range(left.size):
            for y0 in range(0, right.size, 2):
                work = data.copy()
                work["dip"] = np.zeros(3, complex)
                work["ddip"] = np.zeros((3, n_modes), complex)
                work["dip"][0], work["ddip"][0] = left[x], dleft[x]
                width = min(2, right.size - y0)
                work["dip"][1:1 + width] = right[y0:y0 + width]
                work["ddip"][1:1 + width] = dright[y0:y0 + width]
                block = DenseMomentEvaluator(work).evaluate_assignments(
                    initial_state, final_state, assignments, do_HT=self.HT,
                    batch_size=_DIRECT_GENERIC_BATCH_SIZE, integrate_time=integrate_time,
                )
                result[x, y0:y0 + width] = block[0, 1:1 + width]
        return result


























    def _integrate_direct_moment_assignments_incident_scan(
        self,
        assignments,
        initial_state,
        final_state,
        input_data,
        integrator,
        incident_frequencies,
    ):
        n_vib = len(input_data["omega_initial"])
        assignment_array = np.asarray(assignments, dtype=int)
        if assignment_array.ndim == 1:
            assignment_array = assignment_array[:, np.newaxis]
        worker_count = min(self.workers, max(1, len(assignments)))
        assignment_chunks = list(np.array_split(assignment_array, worker_count))
        executor = self._get_direct_executor(worker_count)
        times, weights = self.electronic_time_grid(input_data, integrator)
        self._resolved_integration_points = max(
            self._resolved_integration_points, int(times.size)
        )
        chunk_size = self._direct_time_chunk_size(
            n_vib,
            integrator,
            initial_state,
            final_state,
            len(assignments),
        )
        reference_incident = input_data["incident_frequency_au"]
        incident_frequencies = np.asarray(list(dict.fromkeys(incident_frequencies)))
        gamma_shape = (self.gamma_values.size,) if self.gamma_values.size > 1 else ()
        accumulators = {
            incident_frequency: {
                trans_indices: np.zeros(gamma_shape + (3, 3), dtype=np.complex128)
                for trans_indices in assignments
            }
            for incident_frequency in incident_frequencies
        }
        blocks, intermediate_constants = self._prepare_intermediate_constants(
            input_data
        )

        phase = 0.0
        for chunk_start in range(0, integrator.n_points, chunk_size):
            chunk_end = min(chunk_start + chunk_size, integrator.n_points)
            chunk_len = chunk_end - chunk_start
            chunk_data = self._direct_required_chunk_data(input_data, n_vib, chunk_len)
            chunk_times = np.empty(chunk_len, dtype=float)

            for local_i in range(chunk_len):
                i = chunk_start + local_i
                time = times[i]
                weight = weights[i]
                chunk_times[local_i] = time
                if blocks is not None:
                    prefactor, eta, D_inv, C_inv, phase = get_block_intermediates(
                        input_data["omega_initial"],
                        input_data["omega_target"],
                        input_data["energy_diff"],
                        input_data["gamma"],
                        input_data["J"],
                        input_data["K"],
                        time,
                        phase,
                        blocks,
                        intermediate_constants,
                    )
                else:
                    prefactor, eta, D_inv, C_inv, phase = get_intermediates(
                        input_data["omega_initial"],
                        input_data["omega_target"],
                        input_data["energy_diff"],
                        input_data["gamma"],
                        input_data["J"],
                        input_data["K"],
                        time,
                        phase,
                        intermediate_constants,
                    )
                chunk_data["prefactor"][local_i] = weight * prefactor
                chunk_data["eta"][:, local_i] = eta
                chunk_data["exp_omega"][:, local_i] = np.exp(
                    1j * input_data["omega_initial"] * time
                )
                chunk_data["D_inv"][:, :, local_i] = D_inv
                chunk_data["C_inv"][:, :, local_i] = C_inv

            if executor is None:
                partial_batches = [
                    self._evaluate_direct_assignment_chunk(
                        chunk_data,
                        initial_state,
                        final_state,
                        assignment_chunks[0],
                        integrate_time=False,
                    )
                ]
            else:
                futures = [
                    executor.submit(
                        self._evaluate_direct_assignment_chunk,
                        chunk_data,
                        initial_state,
                        final_state,
                        assignment_chunk,
                        integrate_time=False,
                    )
                    for assignment_chunk in assignment_chunks
                ]
                partial_batches = [future.result() for future in futures]

            phase_corrections = build_branch_phases(
                incident_frequencies - reference_incident, chunk_times
            )
            if gamma_shape:
                phase_corrections = (
                    phase_corrections[None, :, :]
                    * np.exp(
                        -(self.gamma_values[:, None, None] - self.gamma) * cm_1_to_au
                        * chunk_times[None, None, :]
                    )
                )
            for assignment_chunk, alpha_time in zip(
                assignment_chunks, partial_batches
            ):
                alpha_batches = np.einsum(
                    "xyat,gft->fgxya" if gamma_shape else "xyat,ft->fxya",
                    alpha_time,
                    phase_corrections,
                    optimize=True,
                )
                for frequency_index, incident_frequency in enumerate(
                    incident_frequencies
                ):
                    alpha_batch = alpha_batches[frequency_index]
                    for assignment_index, trans_indices in enumerate(
                        assignment_chunk
                    ):
                        accumulators[incident_frequency][tuple(trans_indices)] += (
                            alpha_batch[..., assignment_index]
                        )

        return accumulators

    def _construct_direct_transitions(
        self,
        assignments,
        alpha_by_assignment,
        initial_state,
        final_state,
        max_modes,
        incident_frequency,
    ):
        assignments = list(assignments)
        transition_dtype = make_transition_dtype(max_modes)
        transitions = np.zeros(len(assignments), dtype=transition_dtype)
        transitions["mode_indices"] = -1
        transitions["initial_quanta"] = -1
        transitions["final_quanta"] = -1
        incident_frequency_cm = incident_frequency / cm_1_to_au
        intensity_getter = IntensityGetter(
            optical_rotation=False,
            incident_frequency=incident_frequency_cm,
        )

        for assignment_index, trans_indices in enumerate(assignments):
            frequency, weight = frequency_and_weight(
                self.all_input_data[0],
                trans_indices,
                initial_state,
                final_state,
                self.temperature,
            )
            alpha = alpha_by_assignment[trans_indices]
            intensity = intensity_getter.get(
                frequency / cm_1_to_au,
                alpha=alpha,
            )

            if self.print_tensors:
                print_transition_result(
                    {"alpha": alpha},
                    trans_indices,
                    initial_state,
                    final_state,
                    frequency,
                    intensity,
                    weight,
                    temperature=self.temperature,
                    print_tensors=True,
                    output=self._capture_tensor_report,
                )

            populate_transition_record(
                transitions,
                trans_indices,
                initial_state,
                final_state,
                frequency,
                intensity,
                weight,
                incident_frequency_cm,
                record_index=assignment_index,
            )

        return transitions












    def get_transitions_direct_moment(self, initial_state, final_state, max_modes):
        n_vib = self.all_input_data[0]["omega_initial"].shape[0]
        extra_shape = tuple(n_vib for _ in final_state)
        assignments = list(
            self._iter_unique_transition_assignments(
                initial_state,
                final_state,
                extra_shape,
            )
            )
        integrator = self._make_integrator(
            tensor_eval_settings=self.tensor_eval_settings,
        )

        gamma_shape = (self.gamma_values.size,) if self.gamma_values.size > 1 else ()
        if self.do_optical_rotation:
            shapes = {"alpha": (3, 3), "G": (3, 3), "G_cal": (3, 3), "A": (3, 6), "A_cal": (6, 3)}
            values = {name: {idx: np.zeros(gamma_shape + shape, complex) for idx in assignments} for name, shape in shapes.items()}
        else:
            alpha_by_assignment = {idx: np.zeros(gamma_shape + (3, 3), complex) for idx in assignments}
        for input_data in self.all_input_data:
            partial = self._integrate_direct_moment_assignments(
                assignments, initial_state, final_state, input_data, integrator,
            )
            if self.do_optical_rotation:
                for name in values:
                    for idx in assignments:
                        values[name][idx] += partial[name][idx]
            else:
                for idx, alpha in partial.items():
                    alpha_by_assignment[idx] += alpha
        batches = []
        for gi, gamma in enumerate(self.gamma_values):
            if self.print_tensors and gamma_shape:
                self._capture_tensor_report(
                    f"### Electronic damping Γ = {gamma:g} cm⁻¹; "
                    f"incident = {self._incident_frequency_au / cm_1_to_au:.8g} cm⁻¹"
                )
            if self.do_optical_rotation:
                invariants = {name: np.zeros(shape + extra_shape, complex) for name, shape in shapes.items()}
                for name in values:
                    for idx, value in values[name].items():
                        invariants[name][(...,) + idx] = value[gi] if gamma_shape else value
                records = self.construct_transitions(invariants, initial_state, final_state, max_modes)
            else:
                selected = (
                    {idx: value[gi] for idx, value in alpha_by_assignment.items()}
                    if gamma_shape else alpha_by_assignment
                )
                records = self._construct_direct_transitions(
                    assignments, selected, initial_state, final_state,
                    max_modes, self._incident_frequency_au,
                )
            batches.append(with_damping_coordinate(records, gamma, gi) if gamma_shape else records)
        return np.concatenate(batches) if gamma_shape else batches[0]

    def get_transitions_direct_moment_incident_scan(
        self, initial_state, final_state, max_modes, incident_frequencies
    ):
        n_vib = self.all_input_data[0]["omega_initial"].shape[0]
        extra_shape = tuple(n_vib for _ in final_state)
        assignments = list(
            self._iter_unique_transition_assignments(
                initial_state,
                final_state,
                extra_shape,
            )
        )
        integrator = self._make_integrator(
            tensor_eval_settings=self.tensor_eval_settings,
        )

        reference_incident = float(incident_frequencies[0])
        self._set_active_incident_frequency(reference_incident)
        gamma_shape = (self.gamma_values.size,) if self.gamma_values.size > 1 else ()
        alpha_by_incident = {
            incident_frequency: {
                trans_indices: np.zeros(gamma_shape + (3, 3), dtype=np.complex128)
                for trans_indices in assignments
            }
            for incident_frequency in incident_frequencies
        }

        for input_data in self.all_input_data:
            partial = self._integrate_direct_moment_assignments_incident_scan(
                assignments,
                initial_state,
                final_state,
                input_data,
                integrator,
                incident_frequencies,
            )
            for incident_frequency, partial_by_assignment in partial.items():
                for trans_indices, alpha in partial_by_assignment.items():
                    alpha_by_incident[incident_frequency][trans_indices] += alpha

        transition_batches = []
        for fi, incident_frequency in enumerate(incident_frequencies):
            self._set_active_incident_frequency(incident_frequency)
            incident_frequency_cm = incident_frequency / cm_1_to_au
            self.print(
                "## Incident frequency scan point: "
                f"{incident_frequency_cm:.8f} cm⁻¹ "
                f"({_incident_wavelength_nm(incident_frequency_cm):.8f} nm)"
            )
            for gi, gamma in enumerate(self.gamma_values):
                values = alpha_by_incident[incident_frequency]
                if gamma_shape:
                    values = {idx: value[gi] for idx, value in values.items()}
                if self.print_tensors and gamma_shape:
                    self._capture_tensor_report(
                        f"### Electronic damping Γ = {gamma:g} cm⁻¹; "
                        f"incident = {self._incident_frequency_au / cm_1_to_au:.8g} cm⁻¹"
                    )
                records = self._construct_direct_transitions(
                    assignments, values, initial_state, final_state,
                    max_modes, incident_frequency,
                )
                transition_batches.append(
                    with_damping_coordinate(
                        records, gamma, gi * len(incident_frequencies) + fi
                    ) if gamma_shape else records
                )

        return np.concatenate(transition_batches)

    def _transition_invariant_args(self, invariants, trans_indices):
        args = {"alpha": invariants["alpha"][:, :, *trans_indices]}
        if self.do_optical_rotation:
            args["G"] = invariants["G"][:, :, *trans_indices]
            args["G_cal"] = invariants["G_cal"][:, :, *trans_indices]
            args["A"] = invariants["A"][:, :, *trans_indices]
            args["A_cal"] = invariants["A_cal"][:, :, *trans_indices]
        return args

    def construct_transitions(self, invariants, initial_state, final_state, max_modes):
        transition_dtype = make_transition_dtype(max_modes)

        intensity_getter = IntensityGetter(
            optical_rotation=self.do_optical_rotation,
            incident_frequency=self._incident_frequency_au / cm_1_to_au,
        )
        incident_frequency_cm = self._incident_frequency_au / cm_1_to_au

        extra_shape = invariants["alpha"].shape[2:]
        transitions = np.zeros(extra_shape, dtype=transition_dtype)
        transitions["mode_indices"] = -1
        transitions["initial_quanta"] = -1
        transitions["final_quanta"] = -1
        for trans_indices in self._iter_unique_transition_assignments(
            initial_state, final_state, extra_shape
        ):
            frequency, weight = frequency_and_weight(
                self.all_input_data[0],
                trans_indices,
                initial_state,
                final_state,
                self.temperature,
            )
            invariant_args = self._transition_invariant_args(invariants, trans_indices)
            intensity = intensity_getter.get(frequency / cm_1_to_au, **invariant_args)
            if self.print_tensors:
                print_transition_result(
                    invariant_args,
                    trans_indices,
                    initial_state,
                    final_state,
                    frequency,
                    intensity,
                    weight,
                    temperature=self.temperature,
                    print_tensors=True,
                    output=self._capture_tensor_report,
                )

            populate_transition_record(
                transitions,
                trans_indices,
                initial_state,
                final_state,
                frequency,
                intensity,
                weight,
                incident_frequency_cm,
            )
        return transitions.flatten()
