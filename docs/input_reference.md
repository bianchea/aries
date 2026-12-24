# Input reference

## Input sections

Open [absorption.ini](../examples/absorption.ini) alongside this guide.
The first two sections define the experiment. Keep them when changing
molecules, or reuse the molecular sections to try a different experiment.

## `[spectroscopy]` — interactions and detection

In one-photon absorption the molecule starts in `g`. A probe interacts
once and the detector measures the induced polarization. The labels in
`states` link each electronic state to a `[surface.X]` section. The initial
population can be any declared state, for example `|g><g|` or `|e><e|`.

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

Read `interactions` from left to right. The probe acts once, then
`readout` observes the induced polarization `P`. ARIES generates the
compatible molecular pathways when `interactions.pathways = auto`.

The coordinate `readout-probe` is the time from the probe to detection.
Giving the scan in cm⁻¹ asks ARIES to Fourier transform this delay.
The three numbers in `scan(start, stop, step)` give the first wavenumber,
last wavenumber and spacing. The example returns 2,501 points.

The choice of `signal` determines what ARIES writes to the output.

| `signal` | Quantity returned |
| --- | --- |
| `P` | Complex polarization |
| `absorption(P)` | Absorption cross section |
| `abs2(P)` | Squared magnitude of the polarization |
| `dI(E, B)` | Change in the intensity of pulse B |
| `abs2(A)` | Squared projected amplitude for selected final states |
| `(P,P)` | Two-observation correlation used in [Raman scattering](../examples/rr.ini) |

### Frequency and delay scans

For a finer frequency scan, copy `examples/absorption.ini` to `examples/zoom.ini` and change the following settings:

```ini
[spectroscopy]
coordinates.readout-probe = scan(20000,27000,5) cm-1

[output]
file = results/zoom.csv
```

Run `aries examples/zoom.ini`. The new spectrum samples the band every
5 cm⁻¹ instead of 10 cm⁻¹.
A smaller step puts more points across each line. To change the physical
linewidth, look at `dephasing` in `[transition.g.e]`.

`B-A` is the time reference of pulse B minus that of pulse A. A positive
value places B later. To scan a delay, use the same `scan(start, stop, step)`
syntax as for frequency. For example, the [rephasing 2DES input](../examples/2des_rephasing.ini)
samples three delays between A and B while keeping the waiting time between
B and C fixed.

```ini
coordinates.B-A = scan(0,1,0.5) fs
coordinates.C-B = 5 fs
```

## `[experiment]` — pulses and polarizations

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

The impulsive probe covers a broad frequency range. It travels along Z,
with both probe and detector polarized along X. In solution the molecules
have random orientations, so we use `isotropic`. Use `fixed` for an
oriented sample.

For a Gaussian pulse use `probe.profile = gaussian`. Give the intensity
FWHM in time (`probe.fwhm = 10 fs`) or in wavenumbers
(`probe.fwhm = 500 cm-1`). Alternatively, `probe.width` gives the temporal
standard deviation of the field amplitude. Choose one width convention.
Omit the width for `impulsive` and `cw` fields. The optional
`probe.amplitude` and `probe.phase` set the field strength and phase.
See [Polarization](#polarization) for other detection geometries.

To broaden a Fourier spectrum, set `coordinates.readout-probe.lineshape`
and `coordinates.readout-probe.lineshape.hwhm` for that axis. For projected
Raman lines use `signal.broadening = lorentzian` and `signal.broadening.hwhm`.

## Polarization

Use `U` with a propagation or collection direction. The two transverse
components of an unpolarized beam have equal weights. A detector sums their
intensities. For projected Raman `abs2(A)`, set `readout.polarization = U`
and `readout.direction = +Y`. For two-observation Raman, use

```ini
obs1.polarization = U
obs1.direction = +Y
obs2.polarization = U
obs2.direction = +Y
```

This gives XX + ZZ. With a circular incident beam it combines the RX and RZ
channels. The same field in a conjugate pair uses the same component at both
interactions. Different unpolarized fields are averaged independently. For
`absorption(P)`, set both the field and the parallel analyzer to `U`.
A single unpaired coherent amplitude cannot have an unpolarized analyzer.

To request several polarization configurations in one calculation, use
comma-separated lists. For example, with all directions along +Z,

```ini
A.polarization = X
B.polarization = X, X, Y
C.polarization = X, Y, X
readout.polarization = X, Y, Y
```

The `polarization` axis has indices 1, 2 and 3 for XXXX, XXYY and XYXY.
Single values apply to every column. All lists must have the same length.
The settings share molecular evaluations and each column gives a separate spectrum.

## `[molecule]` — atoms and coordinates

The examples use the same atomic numbers and isotope masses for every state.

```ini
[molecule]
atomic_numbers = @data/three_mode.npz:atomic_numbers
masses = @data/three_mode.npz:masses amu
```

The name after `:` selects an array in the archive. Alternatively,
`source = @S0.fchk` reads both arrays from a [Gaussian checkpoint](#reading-molecular-data-from-gaussian).
If the surface files already supply them, you can omit this section.
All files must agree on atom order and isotope masses.

| Optional keyword | Meaning |
| --- | --- |
| `coordinates` | `cartesian` (default) or `internal` |
| `coordinates.internal.reference` | State whose geometry defines the delocalized internal coordinates. Defaults to the initial state. |
| `coordinates.internal.policy` | `conventional` (default) or `optimized_harmonic` |
| `modes.exclude` | Modes to omit, numbered from 1, for example `1, 2` |
| `modes.exclude_below` | Omit modes below a frequency, for example `50 cm-1` |

The default internal-coordinate construction can use an AS or VG geometry.
The optional `optimized_harmonic` policy requires a Hessian at the geometry
chosen for `coordinates.internal.reference`.

## `[surface.X]` — electronic states

The initial population determines the reference surface. For
`initial = |g><g|`, supply the geometry, energy and Hessian of `g`.
An omitted gradient is zero. File paths are relative to the INI file.

```ini
[surface.g]
energy = 0 hartree
geometry = @data/three_mode.npz:geometry bohr
hessian = @data/three_mode.npz:hessian_g hartree/bohr^2
```

### Harmonic models

Choose the data for each additional surface independently. Supply its
energy at the geometry where the derivatives were evaluated. If you omit
the geometry, ARIES uses the initial geometry. A missing gradient is zero
and a missing Hessian means the initial force field is reused. Supplying
only an energy therefore gives the same potential as the initial state
up to an energy offset when the initial gradient is zero.

The following
examples are alternative definitions of `[surface.e]`. The filenames stand
for arrays from your own electronic structure calculations.

**Adiabatic Hessian (AH).** Supply the optimized geometry, its energy and
the local force constants.

```ini
[surface.e]
energy = 2.48 eV
geometry = @data.npz:geometry_e angstrom
hessian = @data.npz:hessian_e hartree/bohr^2
```

**Including a residual gradient.** A geometry optimization can converge
with a small nonzero gradient. If you have this gradient, add it to the
AH input above.

```ini
gradient = @data.npz:gradient_e hartree/bohr
```

The energy, gradient and Hessian must all refer to the supplied geometry.
ARIES uses the gradient and the local force constants to compute the
displacement from that geometry to the harmonic minimum and the associated
change in energy. Omitting the gradient places the minimum at the supplied
geometry. The same procedure applies to a Hessian evaluated away from
equilibrium, although a local harmonic expansion may become inaccurate
for large displacements.

**Adiabatic shift (AS).** If only the optimized geometry and its energy
are available, omit the Hessian. ARIES obtains the displacement from
the two geometries after alignment.

```ini
[surface.e]
energy = 2.48 eV
geometry = @data.npz:geometry_e angstrom
```

**Gradient at a displaced geometry.** If the geometry is away from the
minimum and you have a gradient there, you can still use the initial
force field.

```ini
[surface.e]
energy = 2.48 eV
geometry = @data.npz:geometry_e angstrom
gradient = @data.npz:gradient_e hartree/bohr
```

ARIES combines the displacement between the geometries with the shift
predicted by the gradient. This changes the minimum and its energy while
retaining the initial frequencies and normal modes. The approximation
is most useful when the two surfaces have similar curvatures.

**Vertical Hessian (VH).** Supply the electronic energy, gradient and
force constants calculated at the initial geometry. Omitting `geometry`
reuses the initial geometry.

```ini
[surface.e]
energy = 2.60 eV
gradient = @data.npz:gradient_e hartree/bohr
hessian = @data.npz:hessian_e hartree/bohr^2
```

**Vertical gradient (VG).** Supply the energy and gradient at the initial
geometry. ARIES locates the minimum using the initial force constants
and subtracts the harmonic relaxation energy from the supplied energy.

```ini
[surface.e]
energy = 2.60 eV
gradient = @data.npz:gradient_e hartree/bohr
```

AS and VG use the reference frequencies with no mode mixing. A pathway
can use the independent-mode solver even if a different pathway visits a
surface with Duschinsky mixing. The Markdown summary lists the model
selected for each state.

Set `population_decay` on the state whose population decays. For example,
`population_decay = 340 cm-1` in `[surface.e]` applies to the excited
population.

### More than two states

For `states = g, e, f` and `initial = |g><g|`, both `e` and `f` are
defined relative to `g`. The order of the names in `states` does not
choose the reference. Changing `coordinates.internal.reference` changes
only where the internal coordinates are constructed.

For example, keep the AH definition of `[surface.e]` above and add a third
state with its own force constants. To neglect Duschinsky rotation for
`f` alone while retaining its frequencies, write

```ini
[surface.f]
energy = 3.10 eV
geometry = @data.npz:geometry_f angstrom
hessian = @data.npz:hessian_f hartree/bohr^2
mode_mixing = false
```

Supply the transition moments connecting the states used in the experiment.
AH and VH include mixing by default. Omit `mode_mixing` on the initial
surface and on AS and VG surfaces.

## `[transition.X.Y]` — transition properties

```ini
[transition.g.e]
electric_dipole = @data/three_mode.npz:mu au
electric_dipole.derivative.1 = @data/three_mode.npz:dmu au/bohr
at = g
dephasing = 170 cm-1
```

The optional derivative adds linear Herzberg–Teller contributions.
`at` identifies the geometry used to evaluate the dipole and its derivatives.
`dephasing` describes the loss of electronic coherence between `g` and `e`.
Declare each pair once.

## `[numerics]` — time integration

For automatic integration, omit the section. Use `estimation_tolerance`
to adjust the grid estimate or `integration = fixed` to specify the points
yourself. See [Integration grids](numerics.md#integration-grids) for examples.

## `[output]` — result files

```ini
[output]
file = results/absorption.csv
format = csv
```

Use `csv` for a spreadsheet or `npz` for NumPy arrays. Match the filename
extension to the format. ARIES also writes a Markdown calculation summary.

## Reading molecular data from Gaussian

In [absorption.ini](../examples/absorption.ini), replace the sections from
`[molecule]` through `[transition.g.e]` with the example below. Keep
`[output]` and place the checkpoints beside the INI file.

Run a frequency calculation for the initial state. For the excited state,
choose a frequency calculation at its minimum (AH), an optimization
without a Hessian (AS), a frequency calculation at the initial geometry
(VH), or a gradient calculation at that geometry (VG). Use the same atom
order and isotopes in both files.

ARIES uses the gradient stored in the checkpoint, including any residual
gradient after optimization. If the checkpoint lacks a Hessian, ARIES
uses the initial force field at the checkpoint geometry. To specify an
AS minimum exactly, provide the geometry and energy as explicit inputs
without a gradient.

If you have binary checkpoints, use Gaussian's `formchk`
utility after the frequency calculations.

```sh
formchk S0.chk S0.fchk
formchk S1.chk S1.fchk
```

The `[molecule]` section reads only atomic numbers and masses. It is
optional here because `[surface.g]` reads the same file. To use internal
coordinates, add `coordinates = internal` under `[molecule]`.

```ini
[molecule]
source = @S0.fchk

[surface.g]
source = @S0.fchk

[surface.e]
source = @S1.fchk

[transition.g.e]
source = @S1.fchk
dephasing = 170 cm-1
```

Gaussian may calculate several excited states in one job. ARIES uses the
state selected for the Gaussian calculation. For example, with
`TD(NStates=10,Root=2)` the excited surface and transition data correspond
to the second root. To use a different state, supply its checkpoint.

The geometry in the transition checkpoint determines where the dipole
and its derivatives were evaluated. Omit `at` for checkpoint imports.
With internal coordinates, that geometry must match a declared surface
after alignment.

Save the edited file as `molecule.ini` beside the checkpoints. Change
the output filename to keep your example spectrum, then run

```sh
aries validate molecule.ini
aries molecule.ini
```

## Preset customization

For `[RR_full]`, add the laser wavenumber to the signed observation
frequency to obtain the Raman shift. When tuning the laser, adjust the
observation scan accordingly.

Use `[2DES_R]` and `[2DES_NR]` in separate inputs for a two-state model.
They return complex polarizations at a waiting time of 100 fs. The
excitation axis is negative for rephasing and positive for nonrephasing.
Reverse the sign of the rephasing excitation axis and align the grids
before combining the responses. The three-state `[2DES]` preset also
requires an upper surface `f` and transition data including dephasing
for the `g/f` coherence.

For example, replace the `[spectroscopy]` and `[experiment]` sections of
[examples/srs.ini](../examples/srs.ini) with the following. Keep the molecular
and output sections.

```ini
[SRS]

[experiment]
pump.frequency = 21000 cm-1
stokes.frequency = 19500 cm-1
coordinates.stokes-pump = 10 fs
coordinates.readout = scan(19200,20800,10) cm-1
```

This places the Stokes pulse 10 fs after the pump. The detection scan covers
Stokes shifts of 200–1800 cm⁻¹ relative to the pump. Parameters omitted from
`[experiment]` retain the preset values. To change a fixed delay into a scan
or choose a different signal, use an explicit `[spectroscopy]` section.

## Units for explicit inputs

Write the unit after the value or array reference, as in
`energy = 2.48 eV` or `geometry = @data.npz:geometry bohr`.

| Quantity | Accepted units |
| --- | --- |
| Electronic energy, dephasing, population decay | `cm-1`, `eV`, `hartree` |
| Pulse carrier | `cm-1`, `eV`, `hartree`, `nm` |
| Time and phase | `fs` or `au` for time, `rad` for phase |
| Geometry and mass | `angstrom` or `bohr` for geometry, `amu` for mass |
| Gradient | `hartree/bohr`, `eV/angstrom` |
| Hessian | `hartree/bohr^2`, `eV/angstrom^2` |
| Electric dipole and first derivative | `au` and `au/bohr`, respectively |
