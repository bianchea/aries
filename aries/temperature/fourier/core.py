from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from ...constants import au_to_s, cm_1_to_au
from ..incident_scan import validate_frequency_shifts


_FS_TO_AU = 1.0e-15 / au_to_s
_ANGULAR_FREQUENCY_TO_WAVENUMBER_DENSITY = cm_1_to_au / (2.0 * np.pi)


def tau_grid_from_fs(points, dtau_fs):
    """Return a centered tau grid in atomic units."""

    points = int(points)
    if points < 2:
        raise ValueError("Fourier requires at least two grid points")
    dtau_fs = float(dtau_fs)
    if not np.isfinite(dtau_fs) or dtau_fs <= 0.0:
        raise ValueError("dtau_fs must be finite and positive")
    dtau_au = dtau_fs * _FS_TO_AU
    return (np.arange(points, dtype=float) - points // 2) * dtau_au


def tau_window(tau_grid, *, kind=None, width_cm=None):
    """Build an optional tau-domain vibrational broadening window."""

    if kind is None or str(kind).lower() in {"", "none"}:
        return None
    if width_cm is None:
        raise ValueError("Fourier window broadening requires width_cm")
    width_cm = float(width_cm)
    if width_cm <= 0.0:
        raise ValueError("width_cm must be positive")
    tau_grid = np.asarray(tau_grid, dtype=float)
    width_au = width_cm * cm_1_to_au
    kind = str(kind).lower()
    if kind == "lorentzian":
        return np.exp(-width_au * np.abs(tau_grid))
    if kind == "gaussian":
        sigma_au = width_au / np.sqrt(2.0 * np.log(2.0))
        return np.exp(-0.5 * (sigma_au * tau_grid) ** 2)
    raise ValueError("Fourier window kind must be 'none', 'lorentzian', or 'gaussian'")


def final_tau_markers(omega, tau_grid, eta):
    """Return the final-state marker ``exp(-eta*w - i*tau*w)``."""

    omega = np.asarray(omega, dtype=float)
    tau_grid = np.asarray(tau_grid, dtype=float)
    if omega.ndim != 1 or omega.size == 0:
        raise ValueError("omega must be a non-empty one-dimensional array")
    if tau_grid.ndim != 1:
        raise ValueError("tau_grid must be one-dimensional")
    eta = float(eta)
    if eta < 0.0:
        raise ValueError("Fourier eta must be non-negative")
    return np.exp(
        -eta * omega[np.newaxis, :]
        - 1j * tau_grid[:, np.newaxis] * omega[np.newaxis, :]
    )


def final_tau_marker(omega, tau, eta):
    """Return one final-state marker row."""

    return final_tau_markers(omega, np.asarray([tau], dtype=float), eta)[0]


def partition_function_from_boltzmann(boltzmann):
    """Return the harmonic partition function from per-mode factors."""

    boltzmann = np.asarray(boltzmann, dtype=float)
    if boltzmann.ndim != 1 or boltzmann.size == 0:
        raise ValueError("Boltzmann factors must be a non-empty one-dimensional array")
    if np.any(boltzmann < 0.0) or np.any(boltzmann >= 1.0):
        raise ValueError("Boltzmann factors must be in the interval [0, 1)")
    return float(np.exp(-np.sum(np.log1p(-boltzmann))))


def validate_tau_grid_and_shifts(tau_grid, eta, incident_frequency_shifts=None):
    """Normalize the common backend inputs without creating a request object."""

    tau_grid = np.asarray(tau_grid, dtype=float)
    if tau_grid.ndim != 1 or tau_grid.size < 1:
        raise ValueError(
            "Fourier requires a nonempty one-dimensional evaluated grid"
        )
    if not np.all(np.isfinite(tau_grid)):
        raise ValueError("evaluated Raman delays must be finite")
    eta = float(eta)
    if not np.isfinite(eta) or eta < 0.0:
        raise ValueError("Fourier eta must be non-negative and finite")
    shifts = (
        np.zeros(1, dtype=float)
        if incident_frequency_shifts is None
        else np.asarray(incident_frequency_shifts, dtype=float)
    )
    return tau_grid, validate_frequency_shifts(shifts)


def fft_tau_correlation(C_tau, tau_grid, *, eta=0.0, window=None):
    """Transform ``C(tau)=sum I_delta exp(-i Omega_delta tau)``."""

    C_tau = np.asarray(C_tau, dtype=complex)
    tau_grid = np.asarray(tau_grid, dtype=float)
    if (
        C_tau.ndim < 1
        or tau_grid.ndim != 1
        or C_tau.shape[-1] != tau_grid.size
    ):
        raise ValueError(
            "the last C_tau axis must have the same length as one-dimensional tau_grid"
        )
    if tau_grid.size < 2:
        raise ValueError("at least two tau samples are required")
    steps = np.diff(tau_grid)
    dtau = float(steps[0])
    if dtau <= 0.0 or not np.allclose(steps, dtau, rtol=1.0e-10, atol=1.0e-14):
        raise ValueError("tau_grid must be uniformly increasing")

    if window is not None:
        window = np.asarray(window, dtype=float)
        if window.shape != tau_grid.shape:
            raise ValueError("window must have the same shape as tau_grid")
        C = C_tau * window.reshape((1,) * (C_tau.ndim - 1) + window.shape)
    else:
        C = C_tau

    n_tau = tau_grid.size
    omega_au = 2.0 * np.pi * np.fft.fftshift(np.fft.fftfreq(n_tau, d=dtau))
    shift_cm = omega_au / cm_1_to_au
    spec_eta = dtau * n_tau * np.fft.fftshift(
        np.fft.ifft(np.fft.ifftshift(C, axes=(-1,)), axis=-1),
        axes=(-1,),
    )
    spectrum = spec_eta * np.exp(float(eta) * omega_au)
    return shift_cm, omega_au, spectrum


@dataclass(frozen=True)
class FourierGridPlan:
    full_grid: np.ndarray
    evaluated_grid: np.ndarray
    mode: str

    def restore(self, values):
        values = np.asarray(values, dtype=complex)
        if self.mode == "full":
            if values.ndim < 1 or values.shape[-1] != self.full_grid.size:
                raise ValueError("full-grid correlation has an incompatible shape")
            return values.copy()

        points = self.full_grid.size
        center = points // 2
        if values.ndim < 1 or values.shape[-1] != center + 1:
            raise ValueError("positive-grid correlation has an incompatible shape")
        full = np.empty(values.shape[:-1] + (points,), dtype=complex)
        full[..., center] = values[..., 0]
        for offset in range(1, center + 1):
            if center + offset < points:
                full[..., center + offset] = values[..., offset]
            full[..., center - offset] = np.conj(values[..., offset])
        return full


def build_tau_grid_plan(points, dtau_fs, mode):
    full_grid = tau_grid_from_fs(points, dtau_fs)
    mode = str(mode).lower()
    if mode == "full":
        evaluated_grid = full_grid.copy()
    elif mode == "positive":
        evaluated_grid = np.arange(points // 2 + 1, dtype=float) * float(dtau_fs) * _FS_TO_AU
    else:
        raise ValueError("Fourier grid mode must be 'positive' or 'full'")
    return FourierGridPlan(full_grid=full_grid, evaluated_grid=evaluated_grid, mode=mode)


@dataclass
class TauCorrelationBundle:
    """Raw correlation channels produced by one Fourier backend."""

    raw_correlation: np.ndarray
    partition_function: complex
    components: Dict[str, np.ndarray] = field(default_factory=dict)


def _real_activity(values):
    return np.real_if_close(values, tol=1000).real


def _spectral_density(spectrum):
    """Convert an angular-frequency transform to density per cm^-1."""

    return spectrum * _ANGULAR_FREQUENCY_TO_WAVENUMBER_DENSITY


def _finalize_component(raw_evaluated, plan, eta, partition, window, normalize):
    raw_correlation = plan.restore(raw_evaluated)
    shift_cm, omega_au, raw_regularized = fft_tau_correlation(
        raw_correlation,
        plan.full_grid,
        eta=0.0,
        window=window,
    )
    raw_eta_corrected = raw_regularized * np.exp(float(eta) * omega_au)
    if normalize:
        correlation = raw_correlation / partition
        spectrum = raw_eta_corrected / partition
    else:
        correlation = raw_correlation.copy()
        spectrum = raw_eta_corrected.copy()
    return shift_cm, omega_au, {
        "raw_correlation_tau": raw_correlation,
        "correlation_tau": correlation,
        "raw_regularized_spectrum": raw_regularized,
        "raw_eta_corrected_spectrum": raw_eta_corrected,
        "spectrum": spectrum,
    }


def finalize_tau_fft(
    bundle,
    plan,
    *,
    eta,
    normalize=True,
    window_kind=None,
    window_width_cm=None,
    model="factorized",
    include_ht=False,
):
    """Normalize, transform, and flatten one raw Fourier correlation."""

    window = tau_window(
        plan.full_grid,
        kind=window_kind,
        width_cm=window_width_cm,
    )
    shift_cm, omega_au, primary = _finalize_component(
        bundle.raw_correlation,
        plan,
        eta,
        bundle.partition_function,
        window,
        normalize,
    )
    tau_period_au = float(plan.full_grid.size * (plan.full_grid[1] - plan.full_grid[0]))
    result = {
        "activity": _real_activity(_spectral_density(primary["spectrum"])),
        "raw_activity": _real_activity(
            _spectral_density(primary["raw_eta_corrected_spectrum"])
        ),
        "activity_complex": primary["spectrum"],
        "raw_activity_complex": primary["raw_eta_corrected_spectrum"],
        "activity_density_complex": _spectral_density(primary["spectrum"]),
        "raw_activity_density_complex": _spectral_density(
            primary["raw_eta_corrected_spectrum"]
        ),
        "activity_bin_weight": _real_activity(primary["spectrum"] / tau_period_au),
        "raw_activity_bin_weight": _real_activity(
            primary["raw_eta_corrected_spectrum"] / tau_period_au
        ),
        "raw_activity_bin_weight_complex": primary["raw_eta_corrected_spectrum"]
        / tau_period_au,
        "raw_regularized_activity_complex": primary["raw_regularized_spectrum"],
        "eta_corrected_spectrum": primary["spectrum"],
        "correlation_tau": primary["correlation_tau"],
        "raw_correlation_tau": primary["raw_correlation_tau"],
        "tau_grid": plan.full_grid,
        "evaluated_tau_grid": plan.evaluated_grid,
        "tau_evaluated_points": int(plan.evaluated_grid.size),
        "tau_period_au": tau_period_au,
        "tau_eta": float(eta),
        "tau_window": "none"
        if window_kind in {None, "", "none"}
        else str(window_kind),
        "tau_window_width_cm": window_width_cm,
        "tau_window_values": window,
        "angular_frequencies_au": omega_au,
        "shift_frequencies_cm": shift_cm,
        "partition_function": bundle.partition_function,
        "trace_mode": "fourier",
        "temperature_method": "fourier",
        "fourier_backend": str(model).lower(),
        "vibronic_model": "fcht" if include_ht else "fc",
        "tau_grid_mode": plan.mode,
        "activity_units": "activity per cm^-1",
        "activity_complex_units": "activity times atomic time",
        "activity_bin_weight_units": "activity per FFT bin",
        "spectral_density_axis_units": "cm^-1",
        "metadata": {
            "tau_points": int(plan.full_grid.size),
            "tau_evaluated_points": int(plan.evaluated_grid.size),
            "tau_grid_mode": plan.mode,
        },
    }
    # Retain both real and complex bin-weight keys used by the public result.
    result["activity_bin_weight_complex"] = primary["spectrum"] / tau_period_au
    for name, raw_component in bundle.components.items():
        component_shift, component_omega, component = _finalize_component(
            raw_component,
            plan,
            eta,
            bundle.partition_function,
            window,
            normalize,
        )
        if not np.array_equal(component_shift, shift_cm) or not np.array_equal(
            component_omega,
            omega_au,
        ):
            raise RuntimeError("Fourier component grids do not match the primary grid")
        component_density = _spectral_density(component["spectrum"])
        raw_component_density = _spectral_density(
            component["raw_eta_corrected_spectrum"]
        )
        result.update(
            {
                f"raw_correlation_tau_{name}": component["raw_correlation_tau"],
                f"correlation_tau_{name}": component["correlation_tau"],
                f"activity_{name}": _real_activity(component_density),
                f"raw_activity_{name}": _real_activity(raw_component_density),
                f"activity_{name}_complex": component["spectrum"],
                f"raw_activity_{name}_complex": component[
                    "raw_eta_corrected_spectrum"
                ],
                f"activity_{name}_density_complex": component_density,
                f"raw_activity_{name}_density_complex": raw_component_density,
                f"activity_{name}_bin_weight": _real_activity(
                    component["spectrum"] / tau_period_au
                ),
                f"raw_activity_{name}_bin_weight": _real_activity(
                    component["raw_eta_corrected_spectrum"] / tau_period_au
                ),
                f"raw_regularized_activity_{name}_complex": component[
                    "raw_regularized_spectrum"
                ],
            }
        )
    return result
