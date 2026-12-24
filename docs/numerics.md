# Numerical settings

## Integration grids

In a finite-pulse experiment, the delay between two pulses specifies the
separation of their centers. The molecule can interact with either pulse
throughout its duration. For example, in [SRS](../examples/srs.ini),
`coordinates.B-A` sets the experimental delay, while ARIES integrates over
the times of the three interactions preceding detection.

### Automatic integration

Omit `[numerics]` to let ARIES choose the grid. The following commands show
the chronological order of events and the proposed quadrature for each
pathway, respectively, without evaluating the spectrum.

```sh
aries pathways examples/srs.ini
aries inspect examples/srs.ini
```

In the inspection report, look for `INTERNAL QUADRATURE` and
`Number of points`. The estimated row count is an upper bound on the
size of the integration grid.

The default `estimation_tolerance` is `1e-3`. To check convergence, repeat
the calculation with a smaller value and compare the spectra.

```ini
[numerics]
estimation_tolerance = 1e-4
```

This tolerance controls grid selection. It does not bound the spectral
error. The estimate neglects mode mixing, initial vibrational occupations
and Herzberg–Teller terms, so check weak bands particularly carefully.

### Fixed integration

For [impulsive absorption](../examples/absorption.ini), the probe fixes the
interaction time. The only integration variable is the time from the probe
to the observation, `readout-probe`. To set its grid explicitly, append
this section to the input.

```ini
[numerics]
integration = fixed
quadrature.readout-probe.type = gauss_legendre
quadrature.readout-probe.domain = (0,300) fs
quadrature.readout-probe.n_nodes = 1024
```

This integrates the delay between the probe and the observation from 0 to
300 fs using 1024 Gauss–Legendre points. The frequency scan in
`[spectroscopy]` still sets the wavenumbers in the output spectrum.

<details>
<summary>Set different grids for the three intervals in SRS or CARS</summary>

For Gaussian SRS and CARS, number the intervals in chronological order.
For example, the first pathway in `examples/srs.ini` has the sequence
`A+, A-, B+, readout+`.

| Coordinate | Time interval | Events in this pathway |
| --- | --- | --- |
| `interval_0` | t₁ − t₀ | First A interaction to second A interaction |
| `interval_1` | t₂ − t₁ | Second A interaction to B interaction |
| `interval_2` | t₃ − t₂ | B interaction to detection |

The numbering follows the events even when the pulse order changes.
Each interval can have its own range and number of points. For example,
the following grid divides the last interval into three panels with
64, 128 and 192 points, respectively.

```ini
[numerics]
integration = fixed
quadrature.interval_0.type = gauss_legendre
quadrature.interval_0.domain = (0,1) fs
quadrature.interval_0.n_nodes = 32

quadrature.interval_1.type = gauss_legendre
quadrature.interval_1.domain = (0,1) fs
quadrature.interval_1.n_nodes = 32

quadrature.interval_2.type = segmented_gauss_legendre
quadrature.interval_2.domain = (0,300) fs
quadrature.interval_2.breakpoints = 50,150 fs
quadrature.interval_2.n_nodes_per_panel = 64,128,192
```

These values illustrate the syntax for the short pulses in `examples/srs.ini`.
Check convergence by increasing the point counts at fixed time ranges,
then extending the ranges while maintaining the sampling density.

Other experiments may use different coordinates. In two-observation Raman
scattering, for example, a fixed grid can specify the two interaction times
`laser[1]` and `laser[2]` and the observation delay `obs2-obs1`.

</details>

## Parallel calculations

On one machine, `aries input.ini --workers 8` distributes molecular
evaluations over up to eight processes.

To split a response calculation across machines, use `--part I/N`, where parts
are numbered from 1 to N. Each machine needs the same INI and molecular
data. Each machine prepares the same integration grid, either
automatically or from explicit settings. Try the following commands
with `examples/absorption.ini` in place of `input.ini`.

Run one command on each machine. The worker count is local to each machine
and can differ between parts.

```sh
aries input.ini --workers 8 --part 1/2 --output part1.npz
aries input.ini --workers 16 --part 2/2 --output part2.npz
```

Once both jobs finish, collect the NPZ files on one machine and merge
them with the original input. Supply each part exactly once.

```sh
aries merge input.ini part1.npz part2.npz --output merged.csv
```


Merge checks that all parts use the same grid and that none are missing.
ARIES sums the complex responses before applying the detection operation.
For projected amplitudes, parts divide the final states instead. These
calculations require a fixed grid so that each subset uses the same nodes.

## Comparing pulse and damping parameters

For Gaussian pulses with `signal = P` and one detection-frequency axis,
use the fixed interval grid above to compare several dephasing rates.
Replace the single rate in `[transition.g.e]` with

```ini
dephasing = 150, 170, 200 cm-1
```

The unit applies to every value. You can also vary a carrier frequency,
pulse width or population decay rate this way. The molecular response
is evaluated on the common grid and weighted for each setting. A scan
of pulse delay alone can use automatic integration.
