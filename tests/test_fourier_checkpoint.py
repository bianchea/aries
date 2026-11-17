"""Distributed Fourier jobs and refinement must preserve raw complex responses."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import aries.cli as cli
from aries._argparse import parse_args
from aries.scientific_output import write_npz
from aries.temperature import TemperatureOptions, run_temperature
from aries.temperature import runner
from aries.temperature.fourier.checkpoint import (
    HEADER, PREFIX, assemble_samples, manifest, merge_checkpoints,
    read_checkpoint, restore_calculation,
)
from aries.temperature.fourier.core import build_tau_grid_plan
from tests.test_gamma_scan import _data, _rr
from tests.vibronic_helpers import state_from_standard_arrays


KEYS = ("raw_correlation_tau", "correlation_tau", "activity_complex", "activity", "intensity")


def _run(root, options, *, ht=True, optical=False, multi=False, gamma=(200., 400.), modes=6):
    with _rr(root, gamma, ht=ht, optical=optical, n_modes=modes,
             independent=options.backend == "factorized", n_iter=3) as rr:
        if multi:
            data = _data(n_modes=modes)
            data["zero_point_diff"] += 0.001
            data["transition_dipole"] *= 0.4j
            data["Duschinsky_vector"] *= 0.8
            rr.add_state(state_from_standard_arrays(data))
        return run_temperature(rr, options)


def _save(path, result):
    write_npz(path, result)
    return str(path)


def _finalize(cache, bundle, plan, report):
    rr, options = restore_calculation(cache, report)
    try:
        return runner.finalize_checkpoint(rr, options, cache, bundle, plan)
    finally:
        rr.close()


def _assert_equal(actual, expected):
    for key in KEYS:
        reference = expected[key]
        relative = np.linalg.norm(actual[key] - reference) / max(np.linalg.norm(reference), 1e-300)
        assert relative < 1e-10, (key, relative)
    for key in ("partition_function", "shift_frequencies_cm", "incident_frequency", "gamma_cm"):
        np.testing.assert_array_equal(actual[key], expected[key])


@pytest.mark.parametrize("backend,ht,parts,workers", [
    ("dense", False, 1, 1), ("dense", True, 3, 1), ("dense", True, 7, 2),
    ("factorized", False, 3, 1), ("factorized", True, 7, 1), ("factorized", True, 3, 2),
    ("dense", True, 13, 1),
])
def test_parts_assemble_to_complete_complex_spectrum(tmp_path, monkeypatch, backend, ht, parts, workers):
    options = TemperatureOptions(method="fourier", backend=backend, fourier_points=16,
                                 fourier_step_fs=4., workers=workers)
    expected = _run(tmp_path, options, ht=ht)
    calls = []
    name = "dense_correlation" if backend == "dense" else "factorized_correlation"
    original = getattr(runner, name)

    def count(*args, **kwargs):
        calls.append(kwargs["tau_grid"].copy())
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, name, count)
    paths = []
    for i in range(1, parts + 1):
        result = _run(tmp_path, replace(options, part=(i, parts)), ht=ht)
        assert result["fourier_partial"]
        assert "activity_complex" not in result
        paths.append(_save(tmp_path / f"part_{i}.npz", result))
    # Every Gaussian pair-delay system is accounted for once, not once per part.
    combined_delays = np.concatenate(calls)
    np.testing.assert_array_equal(np.sort(combined_delays), expected["evaluated_tau_grid"])
    cache, bundle, plan = merge_checkpoints(paths[::-1])
    actual = _finalize(cache, bundle, plan, tmp_path / "merged.md")
    _assert_equal(actual, expected)
    assert actual["fourier_computed_samples"] == 0
    assert actual["fourier_reused_samples"] == 9
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            assert all(archive[key].dtype.kind != "O" for key in archive.files)


@pytest.mark.parametrize("backend,ht", [("dense", False), ("dense", True),
                                        ("factorized", False), ("factorized", True)])
def test_signed_rroa_channels_survive_sharding_and_finalization(tmp_path, backend, ht):
    options = TemperatureOptions(method="fourier", backend=backend, fourier_points=9)
    expected = _run(tmp_path, options, ht=ht, optical=True, modes=1)
    paths = [_save(tmp_path / f"roa_{i}.npz", _run(
        tmp_path, replace(options, part=(i, 3)), ht=ht, optical=True, modes=1
    )) for i in (1, 2, 3)]
    cache, bundle, plan = merge_checkpoints(paths)
    assert plan.mode == "full"
    assert len(bundle.components) > 3
    result = _finalize(cache, bundle, plan, tmp_path / "merged.md")
    _assert_equal(result, expected)
    for name in bundle.components:
        np.testing.assert_allclose(result[f"raw_correlation_tau_{name}"],
                                   expected[f"raw_correlation_tau_{name}"], rtol=1e-11, atol=1e-9)


def test_multistate_interference_is_not_split_into_incoherent_intensities(tmp_path):
    options = TemperatureOptions(method="fourier", backend="dense", fourier_points=8)
    expected = _run(tmp_path, options, multi=True)
    paths = [_save(tmp_path / f"multi_{i}.npz", _run(
        tmp_path, replace(options, part=(i, 3)), multi=True
    )) for i in (1, 2, 3)]
    cache, bundle, plan = merge_checkpoints(paths)
    assert len(manifest(cache)["state_keys"]) == 2
    _assert_equal(_finalize(cache, bundle, plan, tmp_path / "merged.md"), expected)


@pytest.mark.parametrize("backend,points,step,reused", [
    ("dense", 32, 4., 9), ("dense", 32, 2., 9), ("dense", 32, 3., 3),
    ("factorized", 32, 4., 9), ("factorized", 32, 2., 9),
])
def test_refinement_computes_only_matching_grid_missing_delays(tmp_path, monkeypatch, backend, points, step, reused):
    old_options = TemperatureOptions(method="fourier", backend=backend, fourier_points=16, fourier_step_fs=4.)
    old = _run(tmp_path, old_options)
    base = _save(tmp_path / "old.npz", old)
    fresh_options = replace(old_options, fourier_points=points, fourier_step_fs=step)
    expected = _run(tmp_path, fresh_options)
    name = "dense_correlation" if backend == "dense" else "factorized_correlation"
    original = getattr(runner, name)
    calls = []

    def count(*args, **kwargs):
        calls.append(kwargs["tau_grid"].size)
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, name, count)
    actual = _run(tmp_path, replace(fresh_options, refine_from=base))
    assert calls == [points // 2 + 1 - reused]
    assert actual["fourier_reused_samples"] == reused
    _assert_equal(actual, expected)
    if step == 2.:
        assert actual["shift_frequencies_cm"][1] - actual["shift_frequencies_cm"][0] == pytest.approx(
            old["shift_frequencies_cm"][1] - old["shift_frequencies_cm"][0]
        )


def test_distributed_refinement_merges_base_once_and_only_new_samples(tmp_path):
    options = TemperatureOptions(method="fourier", backend="dense", fourier_points=16, fourier_step_fs=4.)
    old = _run(tmp_path, options)
    base = _save(tmp_path / "base.npz", old)
    target = replace(options, fourier_points=32)
    expected = _run(tmp_path, target)
    parts = [_save(tmp_path / f"extra_{i}.npz", _run(
        tmp_path, replace(target, part=(i, 3), refine_from=base)
    )) for i in (1, 2, 3)]
    assert sum(read_checkpoint(path)[PREFIX + "tau_au"].size for path in parts) == 8
    with pytest.raises(ValueError, match="incomplete Fourier coverage"):
        merge_checkpoints(parts)
    cache, bundle, plan = merge_checkpoints([parts[2], base, parts[0], parts[1]])
    _assert_equal(_finalize(cache, bundle, plan, tmp_path / "refined.md"), expected)


@pytest.mark.parametrize("backend", ["dense", "factorized"])
def test_changing_only_window_reuses_every_sample_without_gaussian_preparation(tmp_path, monkeypatch, backend):
    options = TemperatureOptions(method="fourier", backend=backend, fourier_points=16)
    base = _save(tmp_path / "base.npz", _run(tmp_path, options))
    target = replace(options, spectrum_lineshape="gaussian", spectrum_hwhm_cm=20.)
    expected = _run(tmp_path, target)

    def forbidden(*args, **kwargs):
        pytest.fail("cached postprocessing performed Gaussian work")

    monkeypatch.setattr(runner, "dense_correlation", forbidden)
    monkeypatch.setattr(runner, "factorized_correlation", forbidden)
    monkeypatch.setattr(runner, "prepare_temperature_trace_data", forbidden)
    result = _run(tmp_path, replace(target, refine_from=base))
    assert result["fourier_computed_samples"] == 0
    assert result["fourier_reused_samples"] == 9
    _assert_equal(result, expected)


def test_merge_rejects_missing_duplicate_incompatible_and_corrupt_archives(tmp_path):
    options = TemperatureOptions(method="fourier", backend="dense", fourier_points=16)
    paths = [_save(tmp_path / f"p{i}.npz", _run(tmp_path, replace(options, part=(i, 3)))) for i in (1, 2, 3)]
    with pytest.raises(ValueError, match="incomplete Fourier coverage"):
        merge_checkpoints(paths[:2])
    with pytest.raises(ValueError, match="more than once"):
        merge_checkpoints(paths + paths[:1])
    other = _save(tmp_path / "other.npz", _run(tmp_path, replace(options, part=(3, 3)), gamma=(200., 500.)))
    with pytest.raises(ValueError, match="incompatible Fourier checkpoints"):
        merge_checkpoints(paths[:2] + [other])
    duplicate = tmp_path / "copy.npz"
    duplicate.write_bytes(Path(paths[0]).read_bytes())
    with pytest.raises(ValueError, match="duplicate Raman delays"):
        merge_checkpoints(paths + [str(duplicate)])
    payload = read_checkpoint(paths[0])
    payload[PREFIX + "state_0__J"][0, 0] += 0.1
    write_npz(tmp_path / "corrupt.npz", payload)
    with pytest.raises(ValueError, match="corrupt or incomplete"):
        read_checkpoint(tmp_path / "corrupt.npz")
    np.savez(tmp_path / "legacy.npz", raw_correlation_tau=np.ones(8))
    with pytest.raises(ValueError, match="Older spectrum archives"):
        read_checkpoint(tmp_path / "legacy.npz")


def test_incompatible_refinement_fails_before_pair_evaluation(tmp_path, monkeypatch):
    options = TemperatureOptions(method="fourier", backend="dense", fourier_points=8)
    base = _save(tmp_path / "base.npz", _run(tmp_path, options))

    def forbidden(*args, **kwargs):
        pytest.fail("incompatible refinement reached Gaussian evaluations")

    monkeypatch.setattr(runner, "dense_correlation", forbidden)
    with pytest.raises(ValueError, match="incompatible Fourier checkpoints"):
        _run(tmp_path, replace(options, refine_from=base), ht=False)


def _cli(monkeypatch, argv):
    args = parse_args(argv)
    monkeypatch.setattr(cli, "parse_args", lambda: args)
    cli.main()


def test_cli_independent_nodes_merge_refine_and_rebroaden_without_original_input(tmp_path, monkeypatch):
    source = tmp_path / "model.npz"
    np.savez(source, **_data())
    common = [str(source), "--temperature-method", "fourier", "--temperature", "300", "--HT",
              "--temperature-fourier-backend", "dense", "--integration-type", "exponential", "--integration-exponential-points", "3",
              "--temperature-fourier-points", "16", "--temperature-fourier-step-fs", "4"]
    for i in (1, 2, 3):
        _cli(monkeypatch, common + ["--part", f"{i}/3"])
        assert not (tmp_path / f"model.part{i}of3.csv").exists()
        assert "not a finalized spectrum" in (tmp_path / f"model.part{i}of3.md").read_text()
    parts = [str(tmp_path / f"model.part{i}of3.npz") for i in (1, 2, 3)]
    source.unlink()  # Self-contained checkpoints must not reopen the molecular NPZ.
    _cli(monkeypatch, ["--merge-parts", *parts, "--out-filename", str(tmp_path / "merged.md")])
    _cli(monkeypatch, ["--refine-from", str(tmp_path / "merged.npz"), "--temperature-fourier-points", "32",
                      "--workers", "2", "--out-filename", str(tmp_path / "refined.md")])
    with np.load(tmp_path / "refined.npz", allow_pickle=False) as result:
        assert result["fourier_reused_samples"] == 9
        assert result["fourier_computed_samples"] == 8
        assert result["intensity"].shape == (32,)
    _cli(monkeypatch, ["--merge-parts", str(tmp_path / "refined.npz"),
                      "--spectrum-lineshape", "gaussian", "--out-filename", str(tmp_path / "gauss.md")])
    assert "Reused Raman delays" in (tmp_path / "gauss.md").read_text()
    assert (tmp_path / "gauss.csv").exists()
    cached = read_checkpoint(tmp_path / "gauss.npz")
    assert manifest(cached)["options"]["spectrum_lineshape"] == "gaussian"


def test_cached_zero_is_a_computed_sample_not_a_missing_delay(tmp_path):
    options = TemperatureOptions(method="fourier", backend="dense", fourier_points=8)
    result = _run(tmp_path, options)
    payload = {key: value for key, value in result.items() if key.startswith(PREFIX)}
    payload[PREFIX + "raw"] = payload[PREFIX + "raw"].copy()
    payload[PREFIX + "raw"][:, 0] = 0.0
    plan = build_tau_grid_plan(8, 2., "positive")
    bundle, present = assemble_samples([payload], plan)
    assert np.all(present)
    np.testing.assert_array_equal(bundle.raw_correlation[:, 0], 0.)


def test_unsupported_version_bad_sample_shapes_and_nonfinite_samples_fail(tmp_path):
    payload = read_checkpoint(_save(tmp_path / "good.npz", _run(
        tmp_path, TemperatureOptions(method="fourier", backend="dense", fourier_points=8)
    )))
    import json
    meta = manifest(payload)
    meta["version"] = 999
    write_npz(tmp_path / "version.npz", dict(payload, **{HEADER: np.asarray(json.dumps(meta))}))
    with pytest.raises(ValueError, match="unsupported Fourier checkpoint version"):
        read_checkpoint(tmp_path / "version.npz")
    for value in [payload[PREFIX + "raw"][:, :-1], np.full_like(payload[PREFIX + "raw"], np.nan)]:
        write_npz(tmp_path / "bad.npz", dict(payload, **{PREFIX + "raw": value}))
        with pytest.raises(ValueError, match="invalid complex checkpoint sample"):
            read_checkpoint(tmp_path / "bad.npz")


def test_empty_shard_never_launches_backend_or_workers(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("empty shard evaluated a Gaussian pair")

    monkeypatch.setattr(runner, "dense_correlation", forbidden)
    options = TemperatureOptions(method="fourier", backend="dense", fourier_points=8, part=(100, 100))
    result = _run(tmp_path, options)
    assert result[PREFIX + "raw"].shape == (4, 0)
    read_checkpoint(_save(tmp_path / "empty.npz", result))


def test_npz_write_failure_preserves_existing_archive_and_cleans_temporary(tmp_path, monkeypatch):
    path = tmp_path / "important.npz"
    path.write_bytes(b"previous completed archive")

    def fail(*args, **kwargs):
        raise OSError("simulated full disk")

    monkeypatch.setattr(np, "savez_compressed", fail)
    with pytest.raises(OSError, match="full disk"):
        write_npz(path, {"sample": np.ones(3)})
    assert path.read_bytes() == b"previous completed archive"
    assert list(tmp_path.iterdir()) == [path]


def test_refinement_cannot_overwrite_source_archive(tmp_path, monkeypatch):
    source = tmp_path / "old.npz"
    _save(source, _run(tmp_path, TemperatureOptions(method="fourier", backend="dense", fourier_points=8)))
    before = source.read_bytes()
    with pytest.raises(ValueError, match="must not overwrite an input"):
        _cli(monkeypatch, ["--refine-from", str(source), "--data-filename", str(source)])
    assert source.read_bytes() == before


def test_zero_temperature_and_signed_refinement_preserve_reference(tmp_path):
    options = TemperatureOptions(method="fourier", backend="dense", fourier_points=8,
                                 grid="full", eta_fs=1.)
    with _rr(tmp_path, [200.], n_modes=2, n_iter=3, incident=(0.,), temperature=0.) as rr:
        old = run_temperature(rr, options)
    base = _save(tmp_path / "zero.npz", old)
    payload = read_checkpoint(base)
    rr, restored = restore_calculation(payload, tmp_path / "restored.md")
    try:
        actual = run_temperature(rr, replace(restored, fourier_points=16, refine_from=base))
    finally:
        rr.close()
    with _rr(tmp_path, [200.], n_modes=2, n_iter=3, incident=(0.,), temperature=0.) as rr:
        expected = run_temperature(rr, replace(options, fourier_points=16))
    _assert_equal(actual, expected)
    assert actual["partition_function"] == 1.
    assert actual["fourier_reused_samples"] == 8


def test_same_physics_different_newest_target_grids_cannot_be_merged(tmp_path):
    options = TemperatureOptions(method="fourier", backend="dense", fourier_points=8)
    base = _save(tmp_path / "base.npz", _run(tmp_path, options))
    paths = [base] + [_save(tmp_path / f"target_{points}.npz", _run(
        tmp_path, replace(options, fourier_points=points, refine_from=base, part=(1, 2))
    )) for points in (16, 32)]
    with pytest.raises(ValueError, match="newest target Fourier grid"):
        merge_checkpoints(paths)


@pytest.mark.parametrize("value", ["0/4", "5/4", "1/0", "-1/4", "1.5/4", "1", "1/2/3"])
def test_invalid_cli_parts_are_rejected(value):
    with pytest.raises(SystemExit):
        parse_args(["model.npz", "--temperature-method", "fourier", "--part", value])


@pytest.mark.parametrize("argv", [
    ["--part", "1/4"], ["--temperature-method", "cauchy", "--part", "1/4"],
    ["--merge-parts", "p.npz", "--gamma", "300"],
    ["--refine-from", "p.npz", "--HT"],
    ["model.npz", "--merge-parts", "p.npz"],
    ["--merge-parts", "p.npz", "--refine-from", "old.npz"],
])
def test_cli_rejects_unsupported_or_ignored_archive_options(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)
