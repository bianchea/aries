"""Broadening of discrete transition strengths."""
import numpy as np


def broaden_transition_strengths(strengths, transfers, grid, kind, width):
    """Incoherent sum of unit-area Lorentzian HWHM or Gaussian sigma lines.

    Energies and widths are in Hartree. Strengths end in a transition axis;
    independent incident-frequency or other retained axes precede it.
    """
    strengths = np.asarray(strengths, float)
    transfers, grid = np.asarray(transfers, float), np.asarray(grid, float)
    if strengths.shape[-1:] != transfers.shape or width <= 0:
        raise ValueError('line strengths, transition energies, and width are inconsistent')
    delta = grid[None, :] - transfers[:, None]
    if kind == 'lorentzian':
        lines = width / (np.pi*(delta**2+width**2))
    elif kind == 'gaussian':
        lines = np.exp(-.5*(delta/width)**2)/(np.sqrt(2*np.pi)*width)
    else:
        raise ValueError('unknown physical line shape')
    return np.tensordot(strengths, lines, axes=(-1, 0))
