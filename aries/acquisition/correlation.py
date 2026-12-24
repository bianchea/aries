"""Raw complex molecular correlations, with Cartesian axes retained."""
from .base import Acquisition


class Correlation(Acquisition):
    def evaluate(self, pathways, fields, optics):
        # Coherent channel assembly is complete; no optical measurement follows.
        return pathways
