from pathlib import Path

import numpy as np

from aries.constants import cm_1_to_au
from aries.intensities import IntensityGetter

_DATA_PATH = Path(__file__).resolve().parent / "data.npz"


EXPECTED = {
    (False, False, "DCPI(0)"): 9.255380236674421,
    (False, False, "DCPI(180)"): 9.255380236674423,
    (False, False, "DCPI(90)"): 4.627690118337211,
    (False, False, "DCPII(0)"): 9.255380236674423,
    (False, False, "DCPII(180)"): 9.255380236674423,
    (False, False, "DCPII(90)"): 4.627690118337211,
    (False, False, "ICP(0)"): 18.510760473348846,
    (False, False, "ICP(180)"): 18.510760473348846,
    (False, False, "ICP(90*)"): 7.712816863895353,
    (False, False, "ICP(90u)"): 27.76614071002327,
    (False, False, "ICP(90x)"): 9.255380236674423,
    (False, False, "ICP(90z)"): 4.6276901183372114,
    (False, False, "SCP(0)"): 18.510760473348846,
    (False, False, "SCP(180)"): 18.510760473348846,
    (False, False, "SCP(90*)"): 7.712816863895353,
    (False, False, "SCP(90u)"): 27.76614071002327,
    (False, False, "SCP(90x)"): 9.255380236674423,
    (False, False, "SCP(90z)"): 4.6276901183372114,
    (False, True, "DCPI(0)"): -0.04922818059714263,
    (False, True, "DCPI(180)"): -0.19691272238857063,
    (False, True, "DCPI(90)"): -0.14768454179142793,
    (False, True, "DCPII(0)"): -3.8798202094489195e-16,
    (False, True, "DCPII(180)"): -9.972611671204194e-17,
    (False, True, "DCPII(90)"): -1.2798716428149782e-16,
    (False, True, "ICP(0)"): -0.19691272238857085,
    (False, True, "ICP(180)"): -0.196912722388571,
    (False, True, "ICP(90*)"): -0.08204696766190453,
    (False, True, "ICP(90u)"): -0.14768454179142806,
    (False, True, "ICP(90x)"): -0.09845636119428547,
    (False, True, "ICP(90z)"): -0.04922818059714262,
    (False, True, "SCP(0)"): -0.19691272238857008,
    (False, True, "SCP(180)"): -0.1969127223885702,
    (False, True, "SCP(90*)"): -0.0820469676619043,
    (False, True, "SCP(90u)"): -0.14768454179142784,
    (False, True, "SCP(90x)"): -0.1394798450252371,
    (False, True, "SCP(90z)"): -0.049228180597142734,
    (True, False, "DCPI(0)"): 9.255380236674421,
    (True, False, "DCPI(180)"): 9.255380236674423,
    (True, False, "DCPI(90)"): 13.883070355011634,
    (True, False, "DCPII(0)"): 9.255380236674423,
    (True, False, "DCPII(180)"): 9.255380236674421,
    (True, False, "DCPII(90)"): 13.883070355011634,
    (True, False, "ICP(0)"): 18.510760473348846,
    (True, False, "ICP(180)"): 18.510760473348846,
    (True, False, "ICP(90*)"): 7.712816863895353,
    (True, False, "ICP(90u)"): 27.76614071002327,
    (True, False, "ICP(90x)"): 9.255380236674423,
    (True, False, "ICP(90z)"): 4.6276901183372114,
    (True, False, "SCP(0)"): 18.510760473348846,
    (True, False, "SCP(180)"): 18.510760473348846,
    (True, False, "SCP(90*)"): 7.712816863895353,
    (True, False, "SCP(90u)"): 27.76614071002327,
    (True, False, "SCP(90x)"): 9.255380236674423,
    (True, False, "SCP(90z)"): 4.6276901183372114,
    (True, True, "DCPI(0)"): -0.19691272238857124,
    (True, True, "DCPI(180)"): -0.196912722388571,
    (True, True, "DCPI(90)"): -0.14768454179142831,
    (True, True, "DCPII(0)"): 0.0,
    (True, True, "DCPII(180)"): 0.0,
    (True, True, "DCPII(90)"): 0.0,
    (True, True, "ICP(0)"): -0.19691272238857124,
    (True, True, "ICP(180)"): -0.196912722388571,
    (True, True, "ICP(90*)"): -0.08204696766190463,
    (True, True, "ICP(90u)"): -0.14768454179142831,
    (True, True, "ICP(90x)"): -0.09845636119428557,
    (True, True, "ICP(90z)"): -0.04922818059714276,
    (True, True, "SCP(0)"): -0.19691272238857124,
    (True, True, "SCP(180)"): -0.196912722388571,
    (True, True, "SCP(90*)"): -0.08204696766190463,
    (True, True, "SCP(90u)"): -0.14768454179142831,
    (True, True, "SCP(90x)"): -0.09845636119428557,
    (True, True, "SCP(90z)"): -0.04922818059714276,
}


def test_intensities_all_setups():
    data = np.load(_DATA_PATH)
    frequency = 0.25003743101952236 / cm_1_to_au

    base_setups = sorted(set(IntensityGetter.TABLE_CIS) | set(IntensityGetter.TABLE_CID))
    ffr_setups = sorted(set(IntensityGetter.TABLE_FFR_CIS) | set(IntensityGetter.TABLE_FFR_CID))

    for do_ffr, setups in ((False, base_setups), (True, ffr_setups)):
        for do_roa in (False, True):
            for setup in setups:
                if do_roa:
                    a_tensor = IntensityGetter.as_rank3(data["A"])
                    a_cal_tensor = IntensityGetter.as_rank3(data["A_cal"])
                    invariants = IntensityGetter._build_invariants(
                        data["alpha"],
                        G=data["G"],
                        G_cal=data["G_cal"],
                        A=a_tensor,
                        A_cal=a_cal_tensor,
                        E_inc=frequency,
                        E_scat=frequency - data["frequency"],
                    )
                else:
                    invariants = IntensityGetter._build_invariants(
                        data["alpha"],
                        E_inc=frequency,
                        E_scat=frequency - data["frequency"],
                    )

                value = IntensityGetter._raman_intensities(
                    invariants,
                    setup=setup,
                    do_ROA=do_roa,
                    do_FFR=do_ffr,
                )
                expected = EXPECTED[(do_ffr, do_roa, setup)]
                assert np.isclose(value, expected, rtol=1e-12, atol=1e-12), (
                    f"Mismatch for {setup} (FFR={do_ffr}, ROA={do_roa}): "
                    f"{value} vs {expected}"
                )


def test_raman_activity_intensity_conversion_round_trip():
    with np.load(_DATA_PATH) as data:
        incident_frequency = 0.25003743101952236 / cm_1_to_au
        frequency = float(data["frequency"])
        activity = IntensityGetter._raman_intensities(
            IntensityGetter._build_invariants(data["alpha"]),
            setup="SCP(180)",
            do_ROA=False,
            get_activity=True,
        )

    intensity = IntensityGetter.raman_activity_to_intensity(
        activity, frequency, incident_frequency=incident_frequency
    )
    recovered_activity = IntensityGetter.raman_intensity_to_activity(
        intensity, frequency, incident_frequency=incident_frequency
    )
    np.testing.assert_allclose(recovered_activity, activity, rtol=1e-12, atol=0.0)
