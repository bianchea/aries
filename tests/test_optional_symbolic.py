"""Default calculations must not import the optional symbolic stack."""

from pathlib import Path
import subprocess
import sys
import textwrap


def test_default_cli_without_symbolic_dependencies(tmp_path):
    script = textwrap.dedent("""\
        import sys
        sys.modules["symengine"] = None
        sys.modules["opt_einsum"] = None

        import csv
        import numpy as np
        from aries.cli import main
        from aries.property_contractor import PropertyContractor
        from aries.resonance_raman import ResonanceRaman
        from tests.vibronic_helpers import small_standard_input_data

        # Help and both RR/RROA must work with only the default dependencies.
        sys.argv = ["aries", "--help"]
        try:
            main()
        except SystemExit as exc:
            assert exc.code == 0
        np.savez("model.npz", **small_standard_input_data(False))
        for optical in (False, True):
            sys.argv = ["aries", "model.npz", "--HT", "--integration-type",
                        "exponential", "--integration-exponential-points", "3"]
            if optical:
                sys.argv.append("--optical-rotation")
            main()
            with open("model.csv") as stream:
                rows = list(csv.DictReader(stream))
            assert rows
            assert all(np.isfinite(float(row["raman_shift_cm-1"])) for row in rows)

        # Large systems must also fall back to direct evaluation.
        rr = object.__new__(ResonanceRaman)
        rr.raman_backend = "auto"
        rr.do_optical_rotation = False
        assert rr._uses_direct_backend(20)

        try:
            PropertyContractor((0,), (1,), 1).get_equation("dipole", "dipole")
        except ImportError as exc:
            assert "pip install '.[symbolic]'" in str(exc)
        else:
            raise AssertionError("explicit symbolic evaluation should require the extra")
    """)
    # Use the source path even when the interpreter is not installed editable.
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, " + repr(str(root)) + ");" + script,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
