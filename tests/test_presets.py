from pathlib import Path
from shutil import copytree

import pytest

from aries.calculation_ini import load_calculation_ini


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["OPA", "RR", "RR_full", "CARS", "SRS", "2DES_R", "2DES_NR", "2DES"])
def test_preset_matches_explicit_experiment(tmp_path, name):
    copytree(ROOT / "examples/data", tmp_path / "data")
    model = "[molecule]" + (ROOT / "examples/rr.ini").read_text().split("[molecule]")[1]
    if name == "2DES":
        excited, transition = model.split("[surface.e]")[1].split("[transition.g.e]")
        model += "[surface.f]\nenergy = 0.213 hartree\n" + excited.split("hartree\n", 1)[1]
        model += "[transition.e.f]" + transition.replace("at = g", "at = e")
        model += "[transition.g.f]" + transition
    path = tmp_path / "experiment.ini"

    def resolve(sections):
        path.write_text(f"{sections}\n\n{model}\n[output]\nfile = result.csv\nformat = csv\n")
        return load_calculation_ini(path)

    preset = resolve(f"[{name}]")
    explicit = resolve((ROOT / "aries/presets" / f"{name}.ini").read_text())
    for key in ("symbolic_pathways", "axes", "acquisition", "experiment", "observations"):
        assert repr(getattr(preset, key)) == repr(getattr(explicit, key))
