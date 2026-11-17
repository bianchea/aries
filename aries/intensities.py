import sys
from math import pi

import numpy as np

from .constants import avogadro_number


class IntensityGetter:
    """Compute Raman and ROA invariants from transition polarizability tensors.

    Stored fields include the symmetric and antisymmetric electric-dipole
    polarizability tensors, optical-rotation tensors, and electric-quadrupole
    tensors used by the tabulated scattering setups below.
    """

    C_AU = 137.035999679
    BOHR_TO_ANG_EST = 0.52917720859

    INV_KEYS = (
        "alpha2",
        "b_s_alph",
        "b_a_alph",
        "alp_romG",
        "b_s_romG",
        "b_a_romG",
        "b_s_romA",
        "b_a_romA",
        "alp_calG",
        "b_s_calG",
        "b_a_calG",
        "b_s_calA",
        "b_a_calA",
    )

    TABLE_FFR_CIS = {
        "ICP(0)": (4.0, 45.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90x)": (2.0, 45.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90z)": (4.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90u)": (4.0, 45.0, 13.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90*)": (20.0 / 3.0, 9.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(180)": (4.0, 45.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(0)": (4.0, 45.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(90x)": (2.0, 45.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(90z)": (4.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(90u)": (4.0, 45.0, 13.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(90*)": (20.0 / 3.0, 9.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(180)": (4.0, 45.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPI(0)": (4.0, 45.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPI(90)": (2.0, 45.0, 13.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPI(180)": (24.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPII(0)": (24.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPII(90)": (2.0, 45.0, 13.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPII(180)": (4.0, 45.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    }

    TABLE_FFR_CID = {
        "ICP(0)": (8.0, 0.0, 0.0, 0.0, 90.0, 2.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90x)": (4.0, 0.0, 0.0, 0.0, 45.0, 7.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90z)": (8.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90u)": (4.0, 0.0, 0.0, 0.0, 45.0, 13.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90*)": (40.0 / 3.0, 0.0, 0.0, 0.0, 9.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(180)": (8.0, 0.0, 0.0, 0.0, 0.0, 12.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(0)": (8.0, 0.0, 0.0, 0.0, 90.0, 2.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(90x)": (4.0, 0.0, 0.0, 0.0, 45.0, 7.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(90z)": (8.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(90u)": (4.0, 0.0, 0.0, 0.0, 45.0, 13.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(90*)": (40.0 / 3.0, 0.0, 0.0, 0.0, 9.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(180)": (8.0, 0.0, 0.0, 0.0, 0.0, 12.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPI(0)": (8.0, 0.0, 0.0, 0.0, 90.0, 2.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPI(90)": (2.0, 0.0, 0.0, 0.0, 90.0, 26.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPI(180)": (16.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPII(0)": (16.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPII(90)": (2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPII(180)": (8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    }

    TABLE_CIS = {
        "ICP(0)": (4.0, 45.0, 7.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90x)": (2.0, 45.0, 7.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90z)": (4.0, 0.0, 3.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90u)": (4.0, 45.0, 13.0, 15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90*)": (20.0 / 3.0, 9.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(180)": (4.0, 45.0, 7.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(0)": (4.0, 45.0, 7.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(90x)": (2.0, 45.0, 7.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(90z)": (4.0, 0.0, 3.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(90u)": (4.0, 45.0, 13.0, 15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(90*)": (20.0 / 3.0, 9.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "SCP(180)": (4.0, 45.0, 7.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPI(0)": (4.0, 45.0, 1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPI(90)": (2.0, 45.0, 1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPI(180)": (24.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPII(0)": (24.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPII(90)": (2.0, 45.0, 1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "DCPII(180)": (24.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    }

    TABLE_CID = {
        "ICP(0)": (8.0, 0.0, 0.0, 0.0, 45.0, 7.0, 5.0, 1.0, -1.0, -45.0, 5.0, -5.0, -3.0, 1.0),
        "ICP(90x)": (4.0, 0.0, 0.0, 0.0, 45.0, 7.0, 5.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90z)": (8.0, 0.0, 0.0, 0.0, 0.0, 3.0, 5.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90u)": (4.0, 0.0, 0.0, 0.0, 45.0, 13.0, 15.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(90*)": (40.0 / 3.0, 0.0, 0.0, 0.0, 9.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ICP(180)": (8.0, 0.0, 0.0, 0.0, 45.0, 7.0, 5.0, 1.0, -1.0, 45.0, -5.0, 5.0, 3.0, -1.0),
        "SCP(0)": (8.0, 0.0, 0.0, 0.0, 45.0, -5.0, 5.0, -3.0, -1.0, -45.0, -7.0, -5.0, 1.0, 1.0),
        "SCP(90x)": (4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -45.0, -12.0, 0.0, 1.0, 1.0),
        "SCP(90z)": (8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0, -5.0, -1.0, -1.0),
        "SCP(90u)": (4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -45.0, -13.0, -15.0, -1.0, -1.0),
        "SCP(90*)": (40.0 / 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -9.0, -2.0, -2.0, 0.0, 0.0),
        "SCP(180)": (8.0, 0.0, 0.0, 0.0, -45.0, 5.0, -5.0, 3.0, 1.0, -45.0, -7.0, -5.0, 1.0, 1.0),
        "DCPI(0)": (2.0, 0.0, 0.0, 0.0, 45.0, 1.0, 5.0, -1.0, -1.0, -45.0, -1.0, -5.0, -1.0, 1.0),
        "DCPI(90)": (2.0, 0.0, 0.0, 0.0, 45.0, 13.0, 15.0, -1.0, 1.0, -45.0, -13.0, -15.0, -1.0, -1.0),
        "DCPI(180)": (16.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 0.0, -3.0, 0.0, 1.0, 0.0),
        "DCPII(0)": (16.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 0.0, 3.0, 0.0, -1.0, 0.0),
        "DCPII(90)": (2.0, 0.0, 0.0, 0.0, 45.0, 13.0, 15.0, -1.0, 1.0, 45.0, 13.0, 15.0, 1.0, 1.0),
        "DCPII(180)": (2.0, 0.0, 0.0, 0.0, 45.0, 1.0, 5.0, -1.0, -1.0, 45.0, 1.0, 5.0, 1.0, -1.0),
    }

    @staticmethod
    def _convert_y_raman(specabbr, unit_to, unit_from, incfreq=None):
        spec = specabbr.upper()
        if incfreq is None:
            incfreq = 1.0e7 / 532.0
        if unit_to != "I:cm^3/mol/sr":
            raise ValueError("Only I:cm^3/mol/sr conversion is supported.")
        if spec == "RS" and unit_from == "RA:bohr6":
            yfactor = 1.0e-48 * avogadro_number * (2 * pi) ** 4 / 45.0
            yfactor *= IntensityGetter.BOHR_TO_ANG_EST**6

            def xfunc(x):
                return (incfreq - x) ** 4

            return yfactor, xfunc, None
        if spec == "ROA" and unit_from == "ROA:bohr6":
            yfactor = 1.0e-48 * avogadro_number * (2 * pi) ** 4 / 45.0
            yfactor *= IntensityGetter.BOHR_TO_ANG_EST**6

            def xfunc(x):
                return (incfreq - x) ** 4

            return yfactor, xfunc, None
        raise ValueError("Unsupported conversion request.")

    @classmethod
    def raman_activity_to_intensity(cls, activity, frequency, incident_frequency=None):
        yfact, xfunc, _ = cls._convert_y_raman(
            "RS",
            "I:cm^3/mol/sr",
            "RA:bohr6",
            incfreq=incident_frequency,
        )
        return activity * yfact * xfunc(frequency)

    @classmethod
    def raman_intensity_to_activity(cls, intensity, frequency, incident_frequency=None):
        yfact, xfunc, _ = cls._convert_y_raman(
            "RS",
            "I:cm^3/mol/sr",
            "RA:bohr6",
            incfreq=incident_frequency,
        )
        return intensity / (yfact * xfunc(frequency))

    @staticmethod
    def as_rank3(A_like, offdiag_scale=1.0):
        """
        Expand a compressed (3,6) A-like tensor to full (3,3,3), or pass through (3,3,3).

        Parameters
        ----------
        A_like : array_like, shape (3,6) or (3,3,3)
            Rank-3 tensor with the last two indices symmetric. If (3,6),
            the six columns correspond to (xx, yy, zz, xy, xz, yz).
        offdiag_scale : float, optional
            Factor applied to off-diagonal entries when expanding (3,6) → (3,3,3).
            Set to your convention (e.g., 1, 2, or √2). Default is 1.0.

        Returns
        -------
        out : ndarray, shape (3,3,3)
            Expanded rank-3 tensor.

        Raises
        ------
        ValueError
            If the input is not of shape (3,6) or (3,3,3).
        """
        A_like = np.asarray(A_like)
        if A_like.shape == (3, 3, 3):
            return A_like
        if A_like.shape == (3, 6):
            out = np.zeros((3, 3, 3), dtype=A_like.dtype)
            for k, (l, h) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
                if l == h:
                    out[:, l, h] = A_like[:, k]
                else:
                    out[:, l, h] = offdiag_scale * A_like[:, k]
                    out[:, h, l] = offdiag_scale * A_like[:, k]
            return out
        if A_like.shape == (6, 3):
            out = np.zeros((3, 3, 3), dtype=A_like.dtype)
            for k, (l, h) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
                if l == h:
                    out[l, h, :] = A_like[k, :]
                else:
                    out[l, h, :] = offdiag_scale * A_like[k, :]
                    out[h, l, :] = offdiag_scale * A_like[k, :]
            return out
        raise ValueError("A-like tensor must be shape (3,3,3) or compressed (3,6).")

    @staticmethod
    def levi_civita():
        """Return the 3D Levi–Civita tensor ε_{ρδλ} with ε_{012}=+1."""
        e = np.zeros((3, 3, 3), dtype=int)
        e[0, 1, 2] = e[1, 2, 0] = e[2, 0, 1] = 1
        e[0, 2, 1] = e[2, 1, 0] = e[1, 0, 2] = -1
        return e

    _eps = levi_civita.__func__()

    @staticmethod
    def eps_contract_rank3(A):
        """
        Contract a rank-3 tensor with ε on its first two indices:

            T_{ρη} = Σ_{δ,λ} ε_{ρδλ} A_{δλη}

        Parameters
        ----------
        A : ndarray, shape (3,3,3)

        Returns
        -------
        T : ndarray, shape (3,3)
        """
        return np.tensordot(IntensityGetter._eps, A, axes=([1, 2], [0, 1]))

    @classmethod
    def _sum_invariants(cls, invariants, row):
        prefactor = row[0]
        coeffs = row[1:]
        if len(coeffs) != len(cls.INV_KEYS):
            raise ValueError("Coefficient row does not match invariant order.")
        total = 0.0
        for coeff, key in zip(coeffs, cls.INV_KEYS):
            if coeff:
                total += coeff * invariants[key]
        return prefactor, total

    @staticmethod
    def _build_alpha_invariants(alph_s, alph_a):
        return {
            "alpha2": np.real(np.einsum("ii,jj->", alph_s, alph_s.conj())) / 9.0,
            "b_s_alph": np.real(
                3 * np.einsum("ij,ij->", alph_s, alph_s.conj())
                - np.einsum("ii,jj->", alph_s, alph_s.conj())
            ) / 2.0,
            "b_a_alph": 3.0 * np.real(np.einsum("ij,ij->", alph_a, alph_a.conj())) / 2.0,
        }

    @staticmethod
    def _build_G_invariants(alph_s, alph_a, G, G_cal, C_AU):
        inv = {}
        G = np.asarray(G, dtype=np.complex128)
        romG_s = (G + G.T) / 2.0
        romG_a = (G - G.T) / 2.0
        inv["alp_romG"] = np.imag(np.einsum("ii,jj->", alph_s, romG_s.conj())) / (9.0 * C_AU)
        inv["b_s_romG"] = np.imag(
            3 * np.einsum("ij,ij->", alph_s, romG_s.conj())
            - np.einsum("ii,jj->", alph_s, romG_s.conj())
        ) / (2.0 * C_AU)
        inv["b_a_romG"] = 3.0 * np.imag(np.einsum("ij,ij->", alph_a, romG_a.conj())) / (2.0 * C_AU)

        G_cal = np.asarray(G_cal, dtype=np.complex128)
        calG_s = (G_cal + G_cal.T) / 2.0
        calG_a = (G_cal - G_cal.T) / 2.0
        inv["alp_calG"] = np.imag(np.einsum("ii,jj->", alph_s, calG_s.conj())) / (9.0 * C_AU)
        inv["b_s_calG"] = np.imag(
            3 * np.einsum("ij,ij->", alph_s, calG_s.conj())
            - np.einsum("ii,jj->", alph_s, calG_s.conj())
        ) / (2.0 * C_AU)
        inv["b_a_calG"] = 3.0 * np.imag(np.einsum("ij,ij->", alph_a, calG_a.conj())) / (2.0 * C_AU)
        return inv

    @staticmethod
    def _build_A_invariants(alph_s, alph_a, A, A_cal, inc_frq, scat_frq, C_AU, eps, as_rank3):
        inv = {}
        A = as_rank3(A).astype(np.complex128)
        epsA = np.einsum("ikl,klj->ij", eps, A)
        romA1_s = (epsA + epsA.T) / 2.0
        romA1_a = (epsA - epsA.T) / 2.0
        epsA = np.einsum("ijk,lkl->ij", eps, A)
        romA2_a = (epsA - epsA.T) / 2.0
        if inc_frq is not None:
            inv["b_s_romA"] = inc_frq * np.imag(
                1j * np.einsum("ij,ij->", alph_s, romA1_s.conj())
            ) / (2.0 * C_AU)
            inv["b_a_romA"] = inc_frq * np.imag(
                1j * np.einsum("ij,ij->", alph_a, (romA1_a.conj() + romA2_a.conj()))
            ) / (2.0 * C_AU)

        A_cal = as_rank3(A_cal).astype(np.complex128)
        epsA = np.einsum("ikl,ljk->ij", eps, A_cal)
        calA1_s = (epsA + epsA.T) / 2.0
        calA1_a = (epsA - epsA.T) / 2.0
        epsA = np.einsum("ijk,kll->ij", eps, A_cal)
        calA2_a = (epsA - epsA.T) / 2.0
        if scat_frq is not None:
            inv["b_s_calA"] = scat_frq * np.imag(
                1j * np.einsum("ij,ij->", alph_s, calA1_s.conj())
            ) / (2.0 * C_AU)
        if inc_frq is not None:
            inv["b_a_calA"] = inc_frq * np.imag(
                1j * np.einsum("ij,ij->", alph_a, (calA1_a.conj() + calA2_a.conj()))
            ) / (2.0 * C_AU)
        return inv

    @classmethod
    def _build_invariants(
        cls,
        alpha,
        G=None,
        G_cal=None,
        A=None,
        A_cal=None,
        E_inc=None,
        E_scat=None,
    ):
        alpha = np.asarray(alpha, dtype=np.complex128)
        alph_s = (alpha + alpha.T) / 2.0
        alph_a = (alpha - alpha.T) / 2.0

        inv = {key: 0.0 for key in cls.INV_KEYS}
        inv.update(cls._build_alpha_invariants(alph_s, alph_a))

        inc_frq = None
        if E_inc is not None:
            inc_frq = 2 * pi * cls.C_AU * 1.0e-8 * cls.BOHR_TO_ANG_EST * E_inc
        scat_frq = None
        if E_scat is not None:
            scat_frq = 2 * pi * cls.C_AU * 1.0e-8 * cls.BOHR_TO_ANG_EST * E_scat

        if G is not None:
            inv.update(
                cls._build_G_invariants(alph_s, alph_a, G, G_cal, cls.C_AU)
            )

        if A is not None:
            inv.update(
                cls._build_A_invariants(
                    alph_s, alph_a, A, A_cal, inc_frq, scat_frq,
                    cls.C_AU, cls._eps, cls.as_rank3,
                )
            )

        return inv

    @classmethod
    def _raman_intensities(
        cls,
        invariants,
        setup: str = "SCP(180)u",
        do_ROA: bool = False,
        do_FFR: bool = False,
        use_CID: bool = False,
        get_activity: bool = False,
    ) -> float:
        setup_norm = setup.strip().upper()
        mode = None
        mode_token = None
        for token, canonical in (
            ("DCP_II", "DCPII"),
            ("DCPII", "DCPII"),
            ("DCP_I", "DCPI"),
            ("DCPI", "DCPI"),
            ("ICP", "ICP"),
            ("SCP", "SCP"),
        ):
            if setup_norm.startswith(token):
                mode = canonical
                mode_token = token
                break
        if mode is None:
            raise IndexError("Unrecognized Raman setup")

        remainder = setup_norm[len(mode_token):].replace("(", "").replace(")", "")
        remainder = remainder.strip()
        scat = ""
        if remainder.startswith("180"):
            scat = "180"
        elif remainder.startswith("90"):
            suffix = remainder[2:3].lower()
            scat = "90" + suffix if suffix in {"x", "z", "u", "*"} else "90"
        elif remainder.startswith("0"):
            scat = "0"
        else:
            raise IndexError("Unrecognized Raman setup")
        do_CIS = do_ROA is False or (do_ROA and use_CID)
        do_CID = do_ROA

        if scat.startswith("180"):
            scat_key = "180"
        elif scat.startswith("90") and mode in {"DCPI", "DCPII"}:
            scat_key = "90"
        else:
            scat_key = scat
        setup_key = f"{mode}({scat_key})"

        table_cis = cls.TABLE_FFR_CIS if do_FFR else cls.TABLE_CIS
        table_cid = cls.TABLE_FFR_CID if do_FFR else cls.TABLE_CID

        x_CIS = None
        x_CID = None
        a_CIS = None
        a_CID = None
        if do_CIS:
            if setup_key not in table_cis:
                raise IndexError("Unrecognized scattering setup.")
            a_CIS, x_CIS = cls._sum_invariants(invariants, table_cis[setup_key])
        if do_CID:
            if setup_key not in table_cid:
                raise IndexError("Unrecognized scattering setup.")
            a_CID, x_CID = cls._sum_invariants(invariants, table_cid[setup_key])

        if do_ROA:
            if use_CID:
                if abs(x_CIS) > sys.float_info.epsilon:
                    return x_CID / x_CIS if get_activity else (a_CID * x_CID) / (a_CIS * x_CIS)
                return 0.0
            return x_CID if get_activity else a_CID * x_CID
        return x_CIS if get_activity else a_CIS * x_CIS

    def __init__(self, id_rr="SCP(180)", optical_rotation=False, incident_frequency=None):
        '''
        incident_frequency in cm^-1
        '''
        self.optical_rotation = optical_rotation
        self.incident_frequency = incident_frequency

    def load_invariants(
        self,
        frequency: float,
        alpha: np.ndarray,
        G=None,
        G_cal=None,
        A=None,
        A_cal=None,
    ):
        self.scattered_frequency = self.incident_frequency - frequency
        if alpha.shape != (3, 3):
            raise ValueError("alpha must be shape (3,3).")
        alpha = np.asarray(alpha, dtype=np.complex128)
        self.alpha_s = (alpha + alpha.T) / 2.0
        self.alpha_a = (alpha - alpha.T) / 2.0

        if self.optical_rotation:
            if (G is None) or (G_cal is None) or (A is None) or (A_cal is None):
                raise ValueError("G, G_cal, A, A_cal, omega needed for optical_rotation")
            G = np.asarray(G, dtype=np.complex128)
            G_cal = np.asarray(G_cal, dtype=np.complex128)

            if alpha.shape != (3, 3) or G.shape != (3, 3) or G_cal.shape != (3, 3):
                raise ValueError("alpha, G, and G_cal must all be shape (3,3).")

            self.G_s = (G + G.T) / 2.0
            self.G_a = (G - G.T) / 2.0
            self.G_cal_s = (G_cal + G_cal.T) / 2.0
            self.G_cal_a = (G_cal - G_cal.T) / 2.0

            A_mat = self.eps_contract_rank3(self.as_rank3(A))
            A_cal_mat = self.eps_contract_rank3(self.as_rank3(A_cal))

            self.A_s = (A_mat + A_mat.T) / 2.0
            self.A_a = (A_mat - A_mat.T) / 2.0
            self.A_cal_s = (A_cal_mat + A_cal_mat.T) / 2.0
            self.A_cal_a = (A_cal_mat - A_cal_mat.T) / 2.0

        self.alpha = alpha
        if self.optical_rotation:
            self.G = G
            self.G_cal = G_cal
            self.A = self.as_rank3(A)
            self.A_cal = self.as_rank3(A_cal)

    def alpha_sq(self) -> float:
        """α² = |tr(α_s)|² / 9   (Eq. 6)."""
        t = np.trace(self.alpha_s)
        return (np.abs(t) ** 2).real / 9.0

    def beta_s_alpha_sq(self) -> float:
        """β_s(α)² = 1/2 * Re( 3 α_s:α_s* − tr(α_s) tr(α_s)* )   (Eq. 7)."""
        term1 = 3.0 * np.vdot(self.alpha_s, self.alpha_s).real
        t = np.trace(self.alpha_s)
        term2 = (np.abs(t) ** 2).real
        return 0.5 * (term1 - term2)

    def beta_a_alpha_sq(self) -> float:
        """β_a(α)² = (9/2) * ||α_a||_F²   (Eq. 8)."""
        return 1.5 * np.vdot(self.alpha_a, self.alpha_a).real

    def alphaG(self) -> float:
        """αG = (1/9) * Im( tr(α_s) * conj(tr(G_s)) )   (Eq. 9)."""
        ta = np.trace(self.alpha_s)
        tg = np.trace(self.G_s)
        return np.imag(ta * np.conj(tg)) / 9.0

    def beta_s_G_sq(self) -> float:
        """β_s(G)² = (1/2) * Im( 3 α_s:G_s* − tr(α_s) tr(G_s)* )   (Eq. 10)."""
        inner = 3.0 * np.vdot(self.G_s, self.alpha_s) - np.trace(self.alpha_s) * np.conj(
            np.trace(self.G_s)
        )
        return 0.5 * np.imag(inner)

    def beta_a_G_sq(self) -> float:
        """β_a(G)² = (9/2) * Im( conj(G_a):α_a )   (Eq. 11)."""
        inner = np.vdot(self.G_a, self.alpha_a)
        return 4.5 * np.imag(inner)

    def alphaG_cal(self) -> float:
        """Like αG but with G_cal_s (not used in classic SCP formulas)."""
        ta = np.trace(self.alpha_s)
        tg = np.trace(self.G_cal_s)
        return np.imag(ta * np.conj(tg)) / 9.0

    def beta_s_Gcal_sq(self) -> float:
        """Like β_s(G)² but with G_cal_s (optional)."""
        inner = 3.0 * np.vdot(self.G_cal_s, self.alpha_s) - np.trace(self.alpha_s) * np.conj(
            np.trace(self.G_cal_s)
        )
        return 0.5 * np.imag(inner)

    def beta_a_Gcal_sq(self) -> float:
        """Like β_a(G)² but with G_cal_a (optional)."""
        inner = np.vdot(self.G_cal_a, self.alpha_a)
        return 4.5 * np.imag(inner)

    def beta_s_A_sq(self) -> float:
        """β_s(A)² = (ω/2) * Re( conj(A_s):α_s )   (Eq. 15, after ε-contraction)."""
        return 0.5 * self.omega * np.real(np.vdot(self.A_s, self.alpha_s))

    def beta_a_A_sq(self) -> float:
        """β_a(A)² = (ω/2) * Re( conj(A_a):α_a )   (Eq. 16, after ε-contraction)."""
        return 0.5 * self.omega * np.real(np.vdot(self.A_a, self.alpha_a))

    def beta_s_Acal_sq(self) -> float:
        """β_s(𝒜)² = (ω/2) * Re( conj(A_cal_s):α_s )   (Eq. 17, after ε-contraction)."""
        return 0.5 * self.omega * np.real(np.vdot(self.A_cal_s, self.alpha_s))

    def beta_a_Acal_sq(self) -> float:
        """β_a(𝒜)² = (ω/2) * Re( conj(A_cal_a):α_a )   (Eq. 18, after ε-contraction)."""
        return 0.5 * self.omega * np.real(np.vdot(self.A_cal_a, self.alpha_a))

    def yield_terms(self):
        yield self.alpha_sq()
        yield self.beta_s_alpha_sq()
        yield self.beta_a_alpha_sq()
        yield self.alphaG()
        yield self.beta_s_G_sq()
        yield self.beta_a_G_sq()
        yield self.beta_s_A_sq()
        yield self.beta_a_A_sq()
        yield self.alphaG_cal()
        yield self.beta_s_Gcal_sq()
        yield self.beta_a_Gcal_sq()
        yield self.beta_s_Acal_sq()
        yield self.beta_a_Acal_sq()

    def get(
        self,
        frequency,
        alpha: np.ndarray,
        G=None,
        G_cal=None,
        A=None,
        A_cal=None,
    ) -> float:
        """
        All the inputs are assumed in atomic units
        Result are in:
            - cm^3/mol/sr for Resonance Raman
            -             for Resonance Raman Optical Rotation
        """
        self.load_invariants(frequency, alpha, G=G, G_cal=G_cal, A=A, A_cal=A_cal)

        if self.optical_rotation:
            invariants = self._build_invariants(
                self.alpha,
                G=self.G,
                G_cal=self.G_cal,
                A=self.A,
                A_cal=self.A_cal,
                E_inc=self.incident_frequency,
                E_scat=self.scattered_frequency,
            )
            intensity = self._raman_intensities(invariants, do_ROA=self.optical_rotation)
            yfact, xfunc, _ = self._convert_y_raman(
                "ROA",
                "I:cm^3/mol/sr",
                "ROA:bohr6",
                incfreq=self.incident_frequency,
            )
        else:
            invariants = self._build_invariants(
                self.alpha,
                E_inc=self.incident_frequency,
                E_scat=self.scattered_frequency,
            )
            intensity = self._raman_intensities(invariants, do_ROA=self.optical_rotation)
            yfact, xfunc, _ = self._convert_y_raman(
                "RS",
                "I:cm^3/mol/sr",
                "RA:bohr6",
                incfreq=self.incident_frequency,
            )

        return intensity * yfact * xfunc(frequency) / 4.0
