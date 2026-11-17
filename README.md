# ARIES — Resonance Raman and RROA

ARIES calculates resonance Raman (RR) and resonance Raman optical activity
(RROA) spectra from harmonic vibronic models. It supports Franck–Condon and
linear Herzberg–Teller contributions, Duschinsky mixing, laser-frequency scans,
and finite-temperature calculations.

## Installation

Python 3.11 or newer is required. From the source directory:

```bash
pip install .
```

This installs NumPy, SciPy, geomeTRIC, and threadpoolctl, including the
internal-coordinate and numerical performance dependencies.

To also install the symbolic backend with SymEngine and opt_einsum:

```bash
pip install '.[symbolic]'
```

Check the installation with `aries --version`.

## Quick start

```bash
# RR with Herzberg–Teller contributions
aries model.npz --HT --gamma 500

# RROA
aries model.npz --HT --optical-rotation

# Full finite-temperature spectrum
aries model.npz --HT --temperature 300 --temperature-method fourier

# Selected finite-temperature Stokes bands
aries model.npz --HT --temperature 300 --temperature-method cauchy
```

A calculation writes a Markdown report and CSV spectrum next to the input:
`model.md` and `model.csv`. Use `--out-filename` and `--spectrum-filename` to
change these paths. Add `--data-filename result.npz` to save numerical arrays.
`--report-transitions` includes resolved assignments where available;
`--report-tensors` includes evaluated direct/symbolic response tensors.

## Input File Format

ARIES accepts `.npz` files in two formats:

### Electronic format

Use the same electronic NPZ for Cartesian and internal-coordinate calculations:

```bash
aries electronic.npz --HT
aries electronic.npz --HT --internal-coordinates
```

Here `N` is the number of atoms. Hessian and Cartesian derivative indices use
atom-major ordering: `x1, y1, z1, x2, y2, z2, ...`.

| Field | Shape | Units | Required |
|---|---|---|---|
| `coords_initial`, `coords_intermediate` | `(3, N)` | bohr | Initial only |
| `masses` | `(N,)` | amu | Yes |
| `atomic_numbers` or `symbols` | `(N,)` | Integer atomic numbers or element symbols | One of the two |
| `cartesian_hessian_initial`, `cartesian_hessian_intermediate` | `(3N, 3N)` | Hartree/bohr² | Initial only |
| `gradient_initial`, `gradient_target` | `(3, N)` or `(3N,)` | Hartree/bohr | Optional; omitted means stationary |
| `excitation_energy` | scalar | Hartree | Electronic energy difference between the endpoints |
| `transition_dipole` | `(3,)` | Electric-dipole atomic units | Yes |
| `transition_dipole_cart_derivative` | `(3, 3N)` | Stored dipole unit/bohr | With `--HT` |
| `transition_magnetic_dipole` | `(3,)` | Magnetic-dipole atomic units, ARIES phase convention | RROA |
| `transition_magnetic_dipole_cart_derivative` | `(3, 3N)` | Stored magnetic-dipole unit/bohr | RROA with `--HT` |
| `transition_quadrupole` | `(6,)` | ARIES energy-scaled quadrupole, atomic units | RROA |
| `transition_quadrupole_cart_derivative` | `(6, 3N)` | Stored quadrupole unit/bohr | RROA with `--HT` |

For electronic NPZ inputs, omitted target geometry defaults to the initial
geometry. Each missing gradient defaults to zero. Without a target Hessian,
ARIES uses a displaced harmonic oscillator with the initial frequencies and
modes and an identity Duschinsky matrix. Internal coordinates then use the
initial reference chart. Cached target modes and frequencies are ignored.

Supply a target geometry alone for adiabatic shift, or a target gradient alone
for vertical gradient. If both are supplied, ARIES applies the gradient
relaxation at the supplied geometry. Use the electronic energy gap at the
input geometries, before relaxation. With neither displacement nor gradients
and no target Hessian, the two surfaces differ only by the energy gap.

Both coordinate paths derive frequencies and normal modes from the supplied Hessians;
neither requires supplied `L` or frequency arrays. Supply Cartesian property
derivatives so each path can project them into its own modes.

Quadrupole components are ordered `xx, yy, zz, xy, xz, yz`. RROA properties
must follow ARIES's stored gauge and phase conventions: the FCHK converter
applies the imaginary magnetic-dipole factor and stores `-Q / excitation_energy`
for the quadrupole. These conversions are already applied to parsed data.
Parsed velocity-gauge dipoles and their Cartesian derivatives are used for
RROA when available. FCHK conversion requires and preserves both endpoint gradients.

### Alternative format

Precomputed Duschinsky parameters and properties use `M` vibrational modes:

| Field | Shape | Units |
|---|---|---|
| `Duschinsky_matrix` | `(M, M)` | Dimensionless |
| `Duschinsky_vector` | `(M,)` | Mass-weighted normal-coordinate atomic units |
| `zero_point_diff` | scalar | Hartree, model 0-0 energy |
| `harmonic_energies_initial_state`, `harmonic_energies_target_state` | `(M,)` | Hartree, harmonic quantum energies |
| `transition_dipole`, `transition_magnetic_dipole`, `transition_quadrupole` | `(3,)`, `(3,)`, `(6,)` | Stored moment conventions in the electronic table |
| `transition_dipole_harmonic_derivative`, `transition_magnetic_dipole_derivative`, `transition_quadrupole_derivative` | `(3, M)`, `(3, M)`, `(6, M)` | Corresponding stored moment unit per mass-weighted normal coordinate |

The transform uses `Q_initial = J @ Q_target + K`; `J` may be nonorthogonal.

### Preparing input files from Gaussian calculations

Gaussian formatted checkpoint (`.fchk`) files for the ground and excited states can be parsed together:

```bash
aries ground_state.fchk --fchk-intermediate excited_state.fchk --parse-fchk
```

ARIES derives normal modes and frequencies from each Cartesian force-constant
matrix: it mass-weights the Hessian, projects out rigid translations and
rotations, and diagonalizes the vibrational block. It does not read Gaussian's
`Vib-Modes` or `Vib-E2` blocks. Each FCHK must contain a Cartesian Force
Constants block and a finite Cartesian Gradient. The gradient is retained for
the harmonic-surface shifts and stationarity diagnostics.

```bash
aries ground_state.fchk --fchk-intermediate excited_state.fchk \
    --parse-fchk --parse-output states_from_hessian.npz
```

## Calculation controls

### Assigned transitions

`--initial-state` and `--final-state` specify occupation patterns:

| Transition | Initial | Final |
|---|---|---|
| Fundamental | `0` | `1` |
| First overtone | `0` | `2` |
| Combination | `0-0` | `1-1` |
| Hot band | `1` | `2` |
| Anti-Stokes | `1` | `0` |
| Elastic | `0` | `0` |

Calculations evaluate assignments of these patterns to vibrational modes.

### Laser and damping scans

Specify the laser with `--incident-frequency` (cm⁻¹), `--incident-wavelength`
(nm), or `--incident-detuning` (cm⁻¹ relative to the model 0-0 energy).
Without these options the laser is set to the model 0-0 resonance.
Multiple laser values and multiple electronic dampings share Gaussian evaluations:

```bash
aries model.npz --HT --gamma 200 400 800 --incident-detuning -100 0 100 \
    --data-filename scan.npz
```

Damping scans add a `gamma_cm-1` CSV column. NPZ spectral channels are ordered
by damping, then laser frequency; `scan_shape` records both dimensions.

### Broadening and output range

The default vibrational broadening is a unit-area Lorentzian with 10 cm⁻¹
HWHM. Select `--spectrum-lineshape gaussian` or disable broadening with
`--spectrum-lineshape none`. `--spectrum-hwhm-cm` sets the vibrational width;
`--gamma` sets the separate electronic resonance damping.

For direct/Cauchy spectra, `--spectrum-range-cm START STOP` and
`--spectrum-step-cm STEP` set the output grid. For Fourier spectra, the range
crops native FFT bins; the spacing is set by the Raman-time grid.
A restricted range truncates tails without renormalization. Zero padding
does not improve Fourier resolving power.

## Temperature calculations

Choose explicit initial-state enumeration, Cauchy band extraction, or a Fourier
spectrum. These methods average over temperature in different ways:

| Method | Thermal sum | Output | Mode coupling | Main convergence controls |
|---|---|---|---|---|
| Enumeration | Calculate each retained initial-state transition and sum its Boltzmann-weighted contribution | Resolved transitions for the requested occupation change | Full supplied harmonic model | `--temperature-enumeration-max-order`, `--temperature-enumeration-min-percentage`, electronic-time integration |
| Cauchy | Evaluate the thermal trace without enumerating initial states, then extract selected coefficients | Thermally averaged Stokes fundamentals or pure overtones | Independent modes | `--temperature-cauchy-points`, `--temperature-cauchy-radius`, electronic-time integration |
| Fourier | Evaluate the thermal correlation without enumerating initial states and Fourier-transform the Raman-time dependence | Sampled spectrum with Stokes and anti-Stokes shifts | Independent or dense coupled modes | `--temperature-fourier-points`, `--temperature-fourier-step-fs`, electronic-time integration |

Supply `--temperature` in kelvin together with `--temperature-method`.
The method is always explicit: `enumeration`, `cauchy`, or `fourier`. Without
these options, ARIES calculates assigned transitions without thermal averaging.

### Explicit state enumeration

Use enumeration when you need vibrational assignments or want to inspect
individual hot-band contributions. Select `--temperature-method enumeration`
and provide at least one enumeration cutoff:

```bash
aries model.npz --HT --temperature 300 --temperature-method enumeration \
    --temperature-enumeration-max-order 2 \
    --initial-state 0 --final-state 1 --report-transitions
```

`--initial-state` and `--final-state` define the occupation change to apply to
the populated initial states. In this example, the calculation includes the
fundamental and its hot-band counterparts, with initial excitation order at
most two. Combination and signed anti-Stokes patterns are also supported.
The RR backend can be direct or symbolic.

Alternatively, select occupation classes by population relative to the ground
state:

```bash
aries model.npz --HT --temperature 300 --temperature-method enumeration \
    --temperature-enumeration-min-percentage 1 \
    --initial-state 0 --final-state 1 --report-transitions
```

The cutoff retains an occupation class if at least one mode assignment meets
the threshold. It is not a target for cumulative population coverage. The
report gives the retained population fraction and selected-state partition
function; reported populations are normalized over the retained states.
Increase the maximum order or lower the percentage cutoff to check convergence.
Enumeration can become expensive as the number of modes and populated states grows.

### Cauchy band extraction

Use Cauchy when you need thermally averaged one-mode Stokes bands without
listing every initial state:

```bash
aries model.npz --HT --temperature 300 --temperature-method cauchy \
    --initial-state 0 --final-state 2 --temperature-cauchy-points 32
```

This example extracts pure overtones. Use `--final-state 1` for fundamentals.
Cauchy sums the thermal populations analytically through its trace; it does
not use the enumeration cutoffs. It returns selected integrated band strengths,
which the output layer can broaden into a sampled spectrum. It does not
resolve individual hot bands or support combination, elastic, or anti-Stokes
transition patterns.

Cauchy uses independent modes. A coupled model requires an explicitly requested
approximation with `--allow-independent-mode-approximation`, which discards
cross-mode correlations and emits a warning. Use dense Fourier or enumeration
to retain the supplied coupling.

Increase `--temperature-cauchy-points` to check coefficient convergence. The contour radius
is chosen automatically; `--temperature-cauchy-radius` overrides it and must lie between
the active mode's Boltzmann factor and one.

### Fourier spectrum

Use Fourier for a complete sampled thermal spectrum:

```bash
aries model.npz --HT --temperature 300 --temperature-method fourier \
    --temperature-fourier-points 512 --temperature-fourier-step-fs 2
```

Fourier includes the thermal trace without an initial-state population cutoff.
It returns spectral bins rather than assigned transitions, so it does not use
`--initial-state`, `--final-state`, or the enumeration cutoffs to select peaks.
The automatic backend chooses factorized evaluation for independent modes and
dense evaluation for coupled modes; `--temperature-fourier-backend` provides an override.

There are two time grids to converge: electronic time, which controls the
resonance response, and Raman time, which controls the Fourier spectrum.
Increase `--temperature-fourier-points` at fixed time step to extend the Raman-time window
and improve frequency resolution. Reduce `--temperature-fourier-step-fs` to widen the
unaliased frequency range; increase the point count too if you need to retain
the same total duration. Imaginary-time regularization is set by
`--temperature-fourier-eta-fraction` or `--temperature-fourier-eta-fs`; it is separate from the physical
vibrational linewidth.

### Distributed Fourier calculations

Split a Fourier calculation across jobs using `--part I/N`, with the same
calculation settings in every job. Each part writes an NPZ checkpoint:

```bash
aries model.npz --temperature 300 --temperature-method fourier \
    --part 1/2 --data-filename part1.npz --out-filename part1.md
aries model.npz --temperature 300 --temperature-method fourier \
    --part 2/2 --data-filename part2.npz --out-filename part2.md
aries --merge-parts part1.npz part2.npz --out-filename merged.md \
    --data-filename merged.npz
```

Use `--refine-from merged.npz` with matching settings and a larger compatible
Fourier grid to reuse existing delays and calculate only missing samples.

## Backends and workers

`--raman-backend direct` evaluates response tensors through numerical Gaussian
moments. `--raman-backend symbolic` generates symbolic equations and then
contracts them numerically; install it with `pip install '.[symbolic]'`.
These backends apply to assigned transitions and explicit thermal enumeration.
Cauchy and Fourier have their own thermal kernels.

The default is `direct`, independent of which optional packages are installed.
Use `--raman-backend symbolic` to request symbolic equations. An explicit
`--raman-backend auto` retains automatic selection: direct when SymEngine is
absent or for RR systems with at most 12 modes, and symbolic otherwise,
including RROA.

Use the same worker option for all calculation paths:

```bash
aries model.npz --HT --raman-backend symbolic --workers 4
```

- Direct evaluation splits transition assignments across threads.
- Symbolic evaluation splits electronic-time batches across threads, with
  separate contraction caches for each worker. Equation generation and
  phase-sensitive Gaussian preparation remain serial.
- Cauchy and Fourier evaluation use worker processes.

The default is one worker. Small workloads may not benefit from additional
workers. Symbolic contraction settings use `--symbolic-einsum-engine`,
`--symbolic-evaluation-strategy`, and `--symbolic-cache-einsum-path` /
`--symbolic-no-cache-einsum-path`; no separate thread-count option is needed.

## Electronic-time integration

All methods integrate the resonance response over electronic time. This grid
is separate from the Raman-time grid used by Fourier spectra.

| Quadrature | Time grid | Main control | Default |
|---|---|---|---|
| `sinh` | Nonuniform midpoint grid with extra sampling near the origin; the node count follows harmonic-frequency, detuning, and damping scales | `--integration-sinh-density` and `--integration-sinh-tail-cutoff` | Density 10, tail cutoff 1e-10 |
| `exponential` | Nonuniform nodes with equal quadrature weights under the reference exponential damping | `--integration-exponential-points` | 1024 nodes |

### Sinh (default)

```bash
aries model.npz --HT --integration-type sinh \
    --integration-sinh-density 10 --integration-sinh-tail-cutoff 1e-10
```

`--integration-sinh-density` controls sampling density; increase it to check
convergence. `--integration-sinh-tail-cutoff` sets the reference exponential tail cutoff:
the grid reaches `-log(eps) / gamma_min` in atomic units. Smaller cutoffs extend
the time window and may increase the node count. `--integration-exponential-points` does not control
the sinh grid.

### Exponential

```bash
aries model.npz --HT --integration-type exponential --integration-exponential-points 1024
```

Exponential quadrature uses a fixed number of nodes chosen with `--integration-exponential-points`.
Increase that count to check convergence. The sinh density and tail-cutoff
settings do not control this quadrature.

Both quadratures share Gaussian evaluations across a damping scan. The smallest
damping sets the reference exponential decay; sinh also uses the largest
damping to resolve early-time behavior. Neither quadrature guarantees spectral
convergence automatically: compare results after increasing the relevant
sampling controls. Fourier calculations also require a converged Raman-time grid.

## Command-line keywords

`--help` groups options by input preparation, transitions and laser settings,
temperature, electronic integration, outputs, parallelism, and symbolic tuning.
Names must be written in full. Method-specific options require their matching
method: exponential point counts are rejected with sinh integration, enumeration
cutoffs are rejected with Cauchy/Fourier, and symbolic tuning requires an explicit
symbolic backend. Old unprefixed names are removed rather than retained as aliases.

Before evaluation, ARIES prints the resolved settings, for example:

```text
Thermal method: enumeration, maximum initial excitation order 2
Temperature: 300 K
Backend: direct
Electronic integration: sinh, density 10, tail cutoff 1e-10
Workers: 4
```

| Option | Description | Default |
|---|---|---|
| `files` | Input `.npz` files (or `.log`/`.fchk` with `--parse-log`/`--parse-fchk`) | required |
| `--internal-coordinates` | Build the harmonic transform from endpoint Hessians using an internal-coordinate chart | off |
| `--internal-coordinate-policy` | Internal chart policy; also enables preprocessing | — |
| `--internal-coordinate-reference-state` | Reference state for internal-coordinate preprocessing | target, or initial without a target Hessian |
| `--parse-log` | Parse Gaussian `.log` files and output `.npz` | off |
| `--log-intermediate` | Intermediate-state `.log` file to merge | — |
| `--parse-fchk` | Parse Gaussian `.fchk` files and output `.npz` | off |
| `--fchk-intermediate` | Intermediate-state `.fchk` file to merge | — |
| `--parse-output` | Output filename for parsed data | derived from input |
| `--optical-rotation` | Enable RROA calculation | off |
| `--HT` | Include Herzberg–Teller effects | off |
| `--integration-type` | Electronic-time quadrature: `sinh` or `exponential` | sinh |
| `--integration-sinh-density` | Sinh-grid density factor C | 10 |
| `--integration-sinh-tail-cutoff` | Sinh-grid tail cutoff | 1e-10 |
| `--integration-exponential-points` | Exponential integration grid points (sinh selects its count automatically) | 1024 |
| `--gamma` | One or more electronic dampings (cm⁻¹), with shared electronic-time evaluations | 200 |
| `--incident-frequency` | Incident laser frequency (cm⁻¹) | auto (0-0 resonance) |
| `--incident-wavelength` | One or more absolute incident laser wavelengths (nm) | — |
| `--incident-detuning` | One or more detunings (cm⁻¹) from the model `E00` | — |
| `--incident-detuning-range` | Detuning range `START STOP STEP` (cm⁻¹) | — |
| `--raman-backend` | `direct`, `symbolic` (requires `.[symbolic]`), or explicit `auto` | direct |
| `--initial-state` | Initial state (e.g. `0`, `1-1`) | `0` |
| `--final-state` | Final state (e.g. `1`, `2`) | `1` |
| `--temperature` | Temperature (K) | — |
| `--temperature-enumeration-max-order` | Max initial-state excitation order | — |
| `--temperature-enumeration-min-percentage` | Min population cutoff (% of ground state) | — |
| `--vibrational-progression` | Compute progression 0→1, 1→2, …, n-1→n | — |
| `--report-transitions` | Include resolved transition details in Markdown where available | off |
| `--report-tensors` | Include calculated response tensors where available | off |
| `--symbolic-einsum-engine` | Einsum backend: auto, numpy, opt_einsum | auto |
| `--symbolic-evaluation-strategy` | Evaluation: einsum, einsum_dag | einsum |
| `--symbolic-cache-einsum-path` / `--symbolic-no-cache-einsum-path` | Enable/disable einsum path caching | — |
| `--out-filename` | Markdown calculation report | input stem + `.md` |
| `--spectrum-filename` | Machine-readable CSV spectrum | report stem + `.csv` |
| `--data-filename` | Optional numerical result archive (`.npz`) | off |
| `--part I/N` | Independent subset of Fourier Raman delays; 1-based | full calculation |
| `--merge-parts NPZ ...` | Assemble verified Fourier checkpoints and finalize once | off |
| `--refine-from NPZ` | Reuse matching raw Fourier samples and evaluate only missing delays | off |
| `--spectrum-lineshape` | `lorentzian`, `gaussian`, or `none` vibrational broadening | lorentzian |
| `--spectrum-hwhm-cm` | Vibrational spectral HWHM in cm⁻¹ | 10 |
| `--spectrum-range-cm` | Direct/Cauchy grid or Fourier output crop `START STOP` | automatic/full FFT |
| `--spectrum-step-cm` | Direct/Cauchy spectral-grid spacing | ≤ HWHM/5 |
| `--temperature-method` | `enumeration`, `cauchy`, or `fourier`; requires `--temperature` | — |
| `--temperature-cauchy-points` | Cauchy contour integration points (8–64) | 32 |
| `--temperature-cauchy-radius` | Cauchy contour radius (must satisfy Boltzmann_weight < r < 1) | auto |
| `--temperature-fourier-points` | Number of centered Raman-time points | 512 |
| `--temperature-fourier-step-fs` | Raman-time spacing in fs | 2.0 |
| `--temperature-fourier-eta-fraction` | Imaginary-time regularization as a fraction of inverse temperature | 0.05 |
| `--temperature-fourier-eta-fs` | Explicit imaginary-time regularization in fs | — |
| `--temperature-fourier-backend` | Advanced `auto`, `factorized`, or `dense` selection | auto |
| `--allow-independent-mode-approximation` | Allow Cauchy/factorized evaluation to discard coupled-mode correlations, with a warning | off |
| `--temperature-fourier-grid` | Advanced `positive` or `full` Raman-time grid | positive |
| `--temperature-fourier-pair-weight-cutoff` | Advanced dense branch-pair cutoff | 0 |
| `--workers` | Workers for direct/symbolic (threads) and Cauchy/Fourier (processes) evaluation | 1 |

## Tests

GitHub Actions checks Python 3.11–3.13, the optional symbolic backend, package
builds, and the installed CLI on pushes and pull requests.

```bash
pip install '.[test,symbolic]'
pytest -q
```

For tests of the default installation, use `pip install '.[test]'`.
Symbolic comparisons skip when SymEngine is absent. Small synthetic fixtures
cover FCHK parsing; large molecular FCHK files are not bundled. Tests that
require external molecular fixtures skip when those files are unavailable.

## License

MIT License — see [LICENSE](LICENSE).
