import numpy as np
import pytest

from aries.molecular_sources import _fchk


class Source:
    def error(self, section, key, message):
        raise ValueError(message)


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "excited.fchk"
    path.write_text("""Number of atoms I 1
Atomic numbers I N= 1
6
Real atomic weights R N= 1
12.0
Current cartesian coordinates R N= 3
1 2 3
SCF Energy R -10
CIS Energy R -8
ETran scalars I N= 6
2 4 1 2 2 0
ETran state values R N= 8
-9 1 0 0 -8 0 1 0
""")
    return path


def test_selected_root_and_property_geometry(checkpoint):
    surface, *_ = _fchk(Source(), "surface.e", checkpoint, {})
    transition, *_ = _fchk(Source(), "transition.g.e", checkpoint, {})
    assert surface["energy"] == -8
    np.testing.assert_array_equal(transition["electric_dipole"], [0, 1, 0])
    np.testing.assert_array_equal(transition["geometry"], surface["geometry"])


@pytest.mark.parametrize("section", ["surface.e", "transition.g.e"])
def test_invalid_checkpoint_selection_is_rejected(checkpoint, section):
    checkpoint.write_text(checkpoint.read_text().replace("2 4 1 2 2 0", "2 4 1 2 3 0"))
    with pytest.raises(ValueError, match="invalid ETran selected root"):
        _fchk(Source(), section, checkpoint, {})


def test_transition_geometry_comes_from_checkpoint(checkpoint):
    with pytest.raises(ValueError, match="remove at"):
        _fchk(Source(), "transition.g.e", checkpoint, {"at": "g"})
