"""Immutable optional tracing for the production combined Gaussian kernel."""

from dataclasses import dataclass,field
import hashlib,json
from pathlib import Path
import numpy as np


def _freeze_array(value):
    array=np.array(value,copy=True)
    array.setflags(write=False)
    return array


def _scalar_parts(value):
    value=complex(value)
    if value==0:return float("-inf"),0.0
    return float(np.log(abs(value))),float(np.angle(value))


@dataclass(frozen=True)
class GaussianTraceEvent:
    event_id: str
    pathway_id: str
    role: str
    runtime_stage: str
    ket_surface: str = ""
    bra_surface: str = ""
    coordinate_frame: str = "integration"
    mode_ordering: tuple = ()
    snapshot_type: str = "combined_kernel"
    arrays: dict = field(default_factory=dict)
    scalars: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self,"arrays",
          {str(k):_freeze_array(v) for k,v in self.arrays.items()})
        object.__setattr__(self,"scalars",
          {str(k):complex(v) for k,v in self.scalars.items()})
        object.__setattr__(self,"metadata",dict(self.metadata))

    @property
    def deterministic_hash(self):
        digest=hashlib.sha256()
        base=(self.event_id,self.pathway_id,self.role,self.runtime_stage,
          self.ket_surface,self.bra_surface,self.coordinate_frame,
          self.mode_ordering,self.snapshot_type,self.metadata)
        digest.update(json.dumps(base,sort_keys=True,default=str).encode())
        for key,value in sorted(self.arrays.items()):
            digest.update(key.encode());digest.update(str(value.dtype).encode())
            digest.update(str(value.shape).encode());digest.update(value.tobytes())
        for key,value in sorted(self.scalars.items()):
            digest.update(key.encode());digest.update(repr(value).encode())
        return digest.hexdigest()

    def to_dict(self,array_refs=None):
        refs=array_refs or {key:key for key in self.arrays}
        scalar_data={}
        for key,value in self.scalars.items():
            logmag,phase=_scalar_parts(value)
            scalar_data[key]={"real":value.real,"imag":value.imag,
              "log_magnitude":logmag,"phase":phase}
        return {"event_id":self.event_id,"pathway_id":self.pathway_id,
          "role":self.role,"runtime_stage":self.runtime_stage,
          "ket_surface":self.ket_surface,"bra_surface":self.bra_surface,
          "coordinate_frame":self.coordinate_frame,
          "mode_ordering":self.mode_ordering,"snapshot_type":self.snapshot_type,
          "arrays":refs,"scalars":scalar_data,"metadata":self.metadata,
          "deterministic_hash":self.deterministic_hash}


class GaussianRuntimeTrace:
    schema_version="gaussian-runtime-trace/v1"
    def __init__(self,pathway_id="kernel",provenance=None):
        self.pathway_id=str(pathway_id);self.provenance=dict(provenance or {})
        self._events=[];self._frozen=False

    @property
    def events(self):return tuple(self._events)

    def record(self,event):
        if self._frozen:raise RuntimeError("trace is frozen")
        if not isinstance(event,GaussianTraceEvent):raise TypeError("trace event required")
        self._events.append(event)

    def record_combined(self,stage,*,arrays=None,scalars=None,metadata=None,
                        ket_surface="",bra_surface=""):
        index=len(self._events)
        event_id=f"{self.pathway_id}:{index:04d}:{stage}"
        self.record(GaussianTraceEvent(event_id,self.pathway_id,"combined",stage,
          ket_surface,bra_surface,mode_ordering=tuple(
            (metadata or {}).get("mode_ordering",())),
          arrays=arrays or {},scalars=scalars or {},metadata=metadata or {}))

    def freeze(self):
        self._frozen=True;return self

    def compute_hash(self):
        return hashlib.sha256(json.dumps({"schema":self.schema_version,
          "provenance":self.provenance,
          "events":[x.deterministic_hash for x in self._events]},
          sort_keys=True).encode()).hexdigest()

    def serialize_json(self,path):
        path=Path(path);items=[]
        for i,event in enumerate(self._events):
            refs={key:f"event_{i:04d}__{key}" for key in event.arrays}
            items.append(event.to_dict(refs))
        path.write_text(json.dumps({"schema_version":self.schema_version,
          "provenance":self.provenance,"trace_hash":self.compute_hash(),
          "events":items},indent=2)+"\n")

    def serialize_npz(self,path):
        arrays={}
        for i,event in enumerate(self._events):
            for key,value in event.arrays.items():
                arrays[f"event_{i:04d}__{key}"]=value
        np.savez(path,**arrays)
