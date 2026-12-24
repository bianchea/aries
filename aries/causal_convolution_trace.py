"""Immutable observer for the native direct causal-convolution loop."""
from dataclasses import dataclass,field
import hashlib,json
from pathlib import Path
import numpy as np

def _json_complex(z):
 z=complex(z);return {'real':z.real,'imag':z.imag}

@dataclass(frozen=True)
class CausalQuadratureNodeSnapshot:
 pathway_id:str;observation_index:int;observation_time:float;node_id:str;summation_index:int
 integration_coordinate_type:str;t1:float;t2:float;t3:float;tau1:float;tau2:float;tau3:float
 raw_quadrature_weights:tuple;combined_quadrature_weight:float;coordinate_jacobian:float
 pulse_ids:tuple;field_components:tuple;field_values:tuple;field_product:complex
 interval_coherence_sectors:tuple=();interval_damping_rates:tuple=();interval_damping_values:tuple=()
 combined_damping:complex=1+0j;pathway_prefactor:complex=1+0j;interaction_prefactor:complex=1+0j
 additional_static_prefactors:complex=1+0j;gaussian_trace_hash:str='';molecular_scalar_unweighted:complex=0j
 molecular_scalar_hash:str='';final_node_factor:complex=0j;weighted_node_contribution:complex=0j
 coordinate_frame:str='reference';mode_ordering:tuple=();numerical_dtype:str='complex128';schema_version:str='causal-convolution-trace/v1'
 metadata:dict=field(default_factory=dict)
 def __post_init__(self):
  object.__setattr__(self,'field_values',tuple(complex(x) for x in self.field_values));object.__setattr__(self,'metadata',dict(self.metadata))
 @property
 def deterministic_hash(self):
  d=dict(self.__dict__);d['metadata']=self.metadata
  return hashlib.sha256(json.dumps(d,sort_keys=True,default=str).encode()).hexdigest()

class CausalConvolutionTrace:
 schema_version='causal-convolution-trace/v1'
 def __init__(self,pathway_id='pathway',provenance=None,*,molecular_compactor=None,node_consumer=None,retain_gaussian_traces=True):
  self.pathway_id=str(pathway_id);self.provenance=dict(provenance or {});self._nodes=[];self._molecular={};self._gaussian={};self._compact={};self._frozen=False
  self._molecular_compactor=molecular_compactor;self._node_consumer=node_consumer;self._retain_gaussian_traces=bool(retain_gaussian_traces)
 @staticmethod
 def delay_key(delays):return tuple((str(k),float(v)) for k,v in delays.items())
 def record_molecular(self,delays,value,gaussian_trace=None):
  if self._frozen:raise RuntimeError('trace is frozen')
  key=self.delay_key(delays);value=complex(np.asarray(value).reshape(-1)[0]);self._molecular[key]=value
  if gaussian_trace is not None:
   if self._molecular_compactor is not None:self._compact[key]=self._molecular_compactor(gaussian_trace)
   if self._retain_gaussian_traces:self._gaussian[key]=gaussian_trace
 def molecular_record(self,delays):
  key=self.delay_key(delays);g=self._gaussian.get(key);return self._molecular.get(key),('' if g is None else g.compute_hash())
 def record_node(self,node):
  if self._frozen:raise RuntimeError('trace is frozen')
  if not isinstance(node,CausalQuadratureNodeSnapshot):raise TypeError('causal node required')
  self._nodes.append(node)
  if self._node_consumer is not None:
   key=self.delay_key(dict(zip(('t1','t2','t3'),(node.tau1,node.tau2,node.tau3))))
   self._node_consumer(node,self._compact.get(key))
 @property
 def nodes(self):return tuple(self._nodes)
 @property
 def gaussian_traces(self):return dict(self._gaussian)
 @property
 def compact_molecular_records(self):return dict(self._compact)
 def freeze(self):self._frozen=True;[x.freeze() for x in self._gaussian.values() if hasattr(x,'freeze')];return self
 def reconstruct_observation(self,index):
  values=[n.weighted_node_contribution for n in self._nodes if n.observation_index==index]
  total=0j
  for value in values:total=total+value
  return total
 def compute_hash(self):return hashlib.sha256(json.dumps({'schema':self.schema_version,'provenance':self.provenance,'nodes':[x.deterministic_hash for x in self._nodes]},sort_keys=True).encode()).hexdigest()
 def serialize_json(self,path):
  rows=[]
  for n in self._nodes:
   d=dict(n.__dict__)
   for key in ('field_product','combined_damping','pathway_prefactor','interaction_prefactor','additional_static_prefactors','molecular_scalar_unweighted','final_node_factor','weighted_node_contribution'):d[key]=_json_complex(d[key])
   d['field_values']=[_json_complex(x) for x in n.field_values];d['deterministic_hash']=n.deterministic_hash;rows.append(d)
  Path(path).write_text(json.dumps({'schema_version':self.schema_version,'trace_hash':self.compute_hash(),'provenance':self.provenance,'nodes':rows},indent=2,default=str)+'\n')
 def serialize_npz(self,path):
  np.savez(path,observation_index=np.asarray([n.observation_index for n in self._nodes]),observation_time=np.asarray([n.observation_time for n in self._nodes]),summation_index=np.asarray([n.summation_index for n in self._nodes]),delays=np.asarray([[n.tau1,n.tau2,n.tau3] for n in self._nodes]),field_product=np.asarray([n.field_product for n in self._nodes]),weight=np.asarray([n.combined_quadrature_weight for n in self._nodes]),molecular=np.asarray([n.molecular_scalar_unweighted for n in self._nodes]),contribution=np.asarray([n.weighted_node_contribution for n in self._nodes]))
