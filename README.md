# ARIES

ARIES is a general framework for simulating linear and nonlinear vibronic spectra.

Users can define their own spectroscopic experiments by specifying the light–matter interactions, laser pulses and measured signal. The same molecular data can be used to simulate different spectroscopic techniques, including absorption, Raman scattering and multidimensional spectroscopy.

## Features

- Time-dependent vibronic calculations within the harmonic approximation, avoiding explicit sums over intermediate vibrational states.
- Franck–Condon and first-order Herzberg–Teller contributions, including Duschinsky mixing.
- Automatic generation of molecular pathways from user-defined experiments.
- Impulsive, Gaussian and continuous-wave excitation.
- Cartesian and delocalized internal coordinates.
- Electronic dephasing and population decay.

## Installation

ARIES requires Python 3.10 or later. From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

## Defining an experiment

An ARIES input file separates the definition of the experiment from the molecular properties. The `[spectroscopy]` section specifies the interactions and the signal, while `[experiment]` defines the fields and detection geometry.

### Interactions and observables

Consider a molecule with two electronic states, `g` and `e`. A one-photon absorption experiment can be defined as follows:

```ini
[spectroscopy]
states = g, e
initial = |g><g|
interactions = probe+, readout+
interactions.pathways = auto
probe.type = field
readout.type = observation
signal = absorption(P)
coordinates.readout-probe = scan(15000,40000,10) cm-1
```

The system starts in the ground electronic state. The probe interacts with the molecule, and the induced polarization is observed. ARIES automatically generates the compatible molecular pathways.

The signs `+` and `-` select the positive-frequency component of a field and its conjugate, respectively. Each field interaction contributes one order in perturbation theory. The `signal` keyword specifies the quantity to evaluate:

| Signal | Quantity |
| --- | --- |
| `P` | Complex polarization |
| `absorption(P)` | Absorption cross section |
| `abs2(P)` | Squared magnitude of the polarization |
| `dI(E, B)` | Change in the intensity of pulse B |
| `abs2(A)` | Squared projected amplitude for selected final states |
| `(P,P)` | Two-observation correlation |

### Fields and detection

The properties of the probe and the observation are specified separately:

```ini
[experiment]
orientation = isotropic
probe.profile = impulsive
probe.frequency = 25000 cm-1
probe.polarization = X
probe.direction = +Z
readout.polarization = X
readout.direction = +Z
```

This describes an impulsive probe propagating along Z, with excitation and detection polarized along X, for an isotropic sample. For a 10 fs Gaussian pulse, use `probe.profile = gaussian` and `probe.fwhm = 10 fs`. For continuous excitation, use `probe.profile = cw`.

### Experimental coordinates

Coordinates describe relative times between fields or observations. They can be fixed or scanned in the time or frequency domain.

In the absorption example, `coordinates.readout-probe` defines a frequency scan obtained by Fourier transforming the delay between excitation and observation. In a pump–probe experiment, `coordinates.B-A` can instead specify a time delay:

```ini
coordinates.B-A = scan(0,100,5) fs
```

### Nonlinear experiments

The same input structure can describe higher-order experiments. For stimulated Raman scattering (SRS), the pump A interacts twice and the probe B once. The signal is the change in probe intensity:

```ini
interactions = A+, A-, B+, readout+
signal = dI(E, B)
coordinates.B-A = 10 fs
```

These lines illustrate the changes to the `[spectroscopy]` section; the corresponding fields must also be defined. Repeated field labels refer to the same pulse.

Compare the complete [absorption](examples/absorption.ini) and [SRS](examples/srs.ini) inputs: both use the same molecular data, but define different experiments.

## Molecular data

The molecular properties are independent of the experiment.

| Section | Contents |
| --- | --- |
| `[molecule]` | Atomic numbers, masses and coordinate representation |
| `[surface.X]` | Electronic energy and the geometry, gradient or Hessian data defining state X |
| `[transition.X.Y]` | Transition properties between states X and Y, their derivatives and dephasing |

Properties can be supplied explicitly or imported from Gaussian formatted checkpoint files. For example:

```ini
[surface.g]
source = @S0.fchk

[surface.e]
source = @S1.fchk

[transition.g.e]
source = @S1.fchk
dephasing = 170 cm-1
```

With `initial = |g><g|`, supply the geometry, energy and Hessian of
`g`. Each additional state requires an energy. You can expand its
potential at any geometry by supplying the energy and derivatives at
that geometry. ARIES uses the following defaults for each additional state.

- Omit the geometry to use the initial geometry.
- Omit the gradient to place the minimum at the expansion geometry.
- Omit the Hessian to reuse the initial frequencies and normal modes.

These choices give the familiar harmonic models below.

| Excited-state data | Model |
| --- | --- |
| Equilibrium geometry and Hessian | Adiabatic Hessian (AH) |
| Equilibrium geometry | Adiabatic shift (AS) |
| Gradient and Hessian at the initial geometry | Vertical Hessian (VH) |
| Gradient at the initial geometry | Vertical gradient (VG) |

A gradient can also be supplied at a displaced geometry. ARIES uses it
to locate the harmonic minimum and calculate its energy, using the
state's own Hessian if available or the initial force field otherwise.
This also accounts for residual gradients after geometry optimization.

When every state along a pathway shares the initial normal modes,
ARIES can evaluate the Gaussian integrals mode by mode.

See the [input reference](docs/input_reference.md#harmonic-models) for worked
examples and [Gaussian input](docs/input_reference.md#reading-molecular-data-from-gaussian)
for checkpoint preparation.

## Running a calculation

Run the supplied absorption example:

```sh
aries examples/absorption.ini
```

The spectrum is written to `examples/results/absorption.csv`, together with a Markdown calculation summary. Plot `value_real` (cross section in m² per molecule) against `probe_to_readout[cm-1]`, skipping the first metadata line of the CSV.

For your own input, the following commands allow you to validate the definition, examine the generated pathways and inspect the integration grid before evaluating the signal:

```sh
aries validate input.ini
aries pathways input.ini
aries inspect input.ini
aries input.ini
```

The output is configured through the `[output]` section:

```ini
[output]
file = results/spectrum.csv
format = csv
```

CSV and NPZ output formats are supported. Numerical integration grids are selected automatically unless specified in `[numerics]`. Calculations can be parallelized using `--workers`, for example `aries input.ini --workers 8`.

To divide a response calculation between machines, run the same input
with `--part 1/2` and `--part 2/2`, then combine the files with `aries merge`.
See [integration grids and parallel execution](docs/numerics.md) for the commands.

## Examples

The following inputs use the same three-mode model. Run each with
`aries examples/filename.ini`.

| Input | Experiment |
| --- | --- |
| [`absorption.ini`](examples/absorption.ini) | Absorption cross section for an isotropic sample |
| [`opa.ini`](examples/opa.ini) | Linear polarization for one-photon absorption with a Gaussian pulse |
| [`opa_internal.ini`](examples/opa_internal.ini) | One-photon absorption in internal coordinates |
| [`rr.ini`](examples/rr.ini) | Resonance Raman scattering with two observations |
| [`cars.ini`](examples/cars.ini) | Coherent anti-Stokes Raman scattering with Gaussian pulses |
| [`srs.ini`](examples/srs.ini) | Stimulated Raman scattering with Gaussian pulses |
| [`2des_rephasing.ini`](examples/2des_rephasing.ini) | Rephasing two-dimensional electronic spectroscopy with impulsive excitation |
| [`2des_nonrephasing.ini`](examples/2des_nonrephasing.ini) | Nonrephasing two-dimensional electronic spectroscopy with impulsive excitation |


## Documentation

| Guide | Contents |
| --- | --- |
| [Input reference](docs/input_reference.md) | Input syntax, molecular data, Gaussian imports, polarization and preset customization |
| [Numerical settings](docs/numerics.md) | Integration grids, convergence and parallel execution |


## Development

Run the test suite from the repository root:

```sh
python -m pip install ".[test]"
python -m pytest -q
```

For the earlier temperature-dependent resonance Raman and RROA implementation, see the [temperature_rr branch](https://github.com/bianchea/aries/tree/temperature_rr).

## Presets

For common experiments, presets provide predefined `[spectroscopy]` and `[experiment]` sections. They are shortcuts to the general input syntax described above, not a separate computational interface.

| Preset | Calculation |
| --- | --- |
| [`[OPA]`](aries/presets/OPA.ini) | One-photon absorption cross section |
| [`[RR]`](aries/presets/RR.ini) | Resonance Raman spectrum from projected amplitudes |
| [`[RR_full]`](aries/presets/RR_full.ini) | Resonance Raman spectrum from two observations |
| [`[CARS]`](aries/presets/CARS.ini) | Coherent anti-Stokes Raman scattering, squared polarization |
| [`[SRS]`](aries/presets/SRS.ini) | Stimulated Raman scattering, change in Stokes intensity |
| [`[2DES_R]`](aries/presets/2DES_R.ini) | Rephasing polarization, impulsive pulses |
| [`[2DES_NR]`](aries/presets/2DES_NR.ini) | Nonrephasing polarization, impulsive pulses |
| [`[2DES]`](aries/presets/2DES.ini) | Both interaction sequences with Gaussian pulses and three electronic states |


See [Preset customization](docs/input_reference.md#preset-customization) for customization and technique-specific conventions.
