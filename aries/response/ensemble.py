"""Generic coherent ensembles of compiled response pathways."""
from dataclasses import dataclass
from typing import Any, Sequence
import dataclasses
import numpy as np
from ..kernel_semantics import KernelSemantic, KernelSemanticError

def _freeze(value):
    if dataclasses.is_dataclass(value):return (type(value).__name__,tuple((f.name,_freeze(getattr(value,f.name))) for f in dataclasses.fields(value)))
    if isinstance(value,np.ndarray):return ('array',value.shape,str(value.dtype),tuple(value.reshape(-1).tolist()))
    if isinstance(value,dict):return tuple(sorted((str(k),_freeze(v)) for k,v in value.items()))
    if isinstance(value,(list,tuple)):return tuple(_freeze(x) for x in value)
    try:hash(value);return value
    except TypeError:return repr(value)


@dataclass(frozen=True)
class CompiledPathway:
    pathway_id: str
    experiment: Any
    ordering: tuple
    prefactor: complex = 1.0 + 0.0j
    source_branch_pair_id: str | None = None
    field_signature: tuple = ()
    state_sequence: tuple = ()
    readout_signature: tuple = ()
    property_expansion_order: int = 0

    @property
    def identity(self):
        return (_freeze(self.ordering),_freeze(self.source_branch_pair_id),
                _freeze(self.state_sequence),_freeze(self.field_signature),
                _freeze(self.readout_signature),complex(self.prefactor),
                int(self.property_expansion_order))


class CompiledPathwayEnsemble:
    """Own and coherently evaluate unique compiled pathways."""
    def __init__(self, pathways: Sequence[CompiledPathway], pathway_sum="coherent"):
        self.pathways=tuple(pathways)
        if not self.pathways:raise ValueError("pathway ensemble cannot be empty")
        if pathway_sum not in {"coherent", "incoherent"}:raise ValueError("unsupported pathway_sum")
        self.pathway_sum=pathway_sum
        ids=[x.pathway_id for x in self.pathways]
        if len(set(ids))!=len(ids):raise ValueError("duplicate pathway_id")
        identities=[x.identity for x in self.pathways]
        if len(set(identities))!=len(identities):raise ValueError("duplicate pulse-resolved global ordering")
        first=self.pathways[0].experiment;self.output_indices=first.output_indices;self.detections=first.detections
        self._field_registry=_freeze(first.fields);self._detection_registry=_freeze(first.detections)
        for pathway in self.pathways[1:]:
            experiment=pathway.experiment
            if experiment.output_indices != self.output_indices:raise ValueError("incompatible readout output indices")
            if _freeze(experiment.fields) != self._field_registry:raise ValueError("incompatible field registry")
            if _freeze(experiment.detections) != self._detection_registry:raise ValueError("incompatible detection configuration")
        for pathway in self.pathways:
            if (getattr(pathway.experiment, "kernel_semantic", None)
                    is KernelSemantic.PREFACTORED_PATHWAY_KERNEL
                    and complex(pathway.prefactor) != 1+0j):
                raise KernelSemanticError(
                    "CompiledPathway.prefactor would double embedded "
                    "Liouville prefactors")

    def _sum(self, method, *args, return_pathways=False, **kwargs):
        parts={p.pathway_id:p.prefactor*getattr(p.experiment,method)(*args,**kwargs) for p in self.pathways}
        shapes={np.asarray(value).shape for value in parts.values()}
        if len(shapes)!=1:raise ValueError("incompatible pathway output grids or tensor shapes")
        if self.pathway_sum != "coherent" and not return_pathways:
            raise ValueError("incoherent pathways require a detector that sums observables")
        total=sum(parts.values()) if self.pathway_sum == "coherent" else None
        return (total,parts) if return_pathways else total

    def evaluate_molecular(self,times=None,*,return_pathways=False):
        return self._sum('evaluate_molecular',times,return_pathways=return_pathways)
    def convolve(self,time_grids,observation_grid,*,return_pathways=False):
        return self._sum('convolve',time_grids,observation_grid,return_pathways=return_pathways)
    def polarization(self,time_grids,observation_grid,*,return_pathways=False):
        return self.convolve(time_grids,observation_grid,return_pathways=return_pathways)
    def evaluate_impulsive(self,times=None,*,return_pathways=False):
        parts={p.pathway_id:p.prefactor*p.experiment.evaluate_impulsive(times)[0] for p in self.pathways}
        if self.pathway_sum != "coherent" and not return_pathways:
            raise ValueError("incoherent pathways require a detector that sums observables")
        total=sum(parts.values()) if self.pathway_sum == "coherent" else None
        return (total,parts) if return_pathways else total
    def detect(self,polarization,detection_id,observation_grid=None):
        return self.pathways[0].experiment.detect(polarization,detection_id,observation_grid)
    def convolve_and_detect(self,time_grids,observation_grid,detection_id,*,return_pathways=False):
        total,parts=self.convolve(time_grids,observation_grid,return_pathways=True);detected=self.detect(total,detection_id,observation_grid)
        return (detected,parts) if return_pathways else detected
