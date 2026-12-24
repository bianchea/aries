from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from aries.calculation_ini import CalculationInputError, load_calculation_ini


@pytest.fixture
def absorption(tmp_path):
    examples = Path(__file__).resolve().parents[1] / "examples"
    copytree(examples / "data", tmp_path / "data")
    return (examples / "absorption.ini").read_text()


def test_shared_checkpoint_supplies_only_atomic_data(tmp_path, absorption):
    path = tmp_path / "input.ini"
    path.write_text(absorption)
    original = load_calculation_ini(path)
    with np.load(tmp_path / "data/three_mode.npz") as data:
        numbers = " ".join(map(str, data["atomic_numbers"].astype(int)))
        masses = " ".join(map(str, data["masses"].tolist()))
    (tmp_path / "atoms.fchk").write_text(
        f"Number of atoms I 3\nAtomic numbers I N= 3\n{numbers}\n"
        f"Real atomic weights R N= 3\n{masses}\n")
    start = absorption.index("masses =")
    end = absorption.index("[surface.g]")
    text = absorption[:start] + "source = @atoms.fchk\n\n" + absorption[end:]
    path.write_text(text)
    assert load_calculation_ini(path).model.semantic_hash == original.model.semantic_hash
    path.write_text(text.replace("[surface.g]", "masses = @data/three_mode.npz:atomic_numbers amu\n[surface.g]"))
    with pytest.raises(CalculationInputError, match="isotope masses conflict"):
        load_calculation_ini(path)


def test_duplicate_coordinate_settings(tmp_path, absorption):
    path = tmp_path / "input.ini"
    path.write_text(absorption.replace("[surface.g]", "coordinates = internal\n[surface.g]\ncoordinates = cartesian"))
    with pytest.raises(CalculationInputError, match="shared molecular settings"):
        load_calculation_ini(path)
