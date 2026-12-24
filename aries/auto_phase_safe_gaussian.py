"""Structural Gaussian backend policy and exact Wick covariance dependencies."""
from __future__ import annotations

import hashlib,itertools,json
from dataclasses import dataclass,field
from enum import Enum

import numpy as np

AUTO="auto"

G4="block_chain"
G0="dense"
PUBLIC_BACKENDS=(AUTO,G4,G0)
POLICY_VERSION="structural-block-chain/v3"


class GaussianBackend(str, Enum):
    """Gaussian linear-algebra backends; AUTO follows the quadratic graph."""
    AUTO = AUTO
    G4 = G4
    G0 = G0


def normalize_selected_backend(value):
    return normalize_backend(value)


def covariance_node_pairs(planner):
    """Exact unordered node pairs read by generated Wick contractions."""
    # Gaussian dependency planning must also work before coefficient binding.
    # The union of all possible Wick pairs follows directly from occurrences.
    if hasattr(planner,"required_covariance_pairs"):
        return planner.required_covariance_pairs
    pairs=set()
    for term in tuple(getattr(planner,"terms",())):
        occurrences=tuple(getattr(term,"coordinate_occurrences",()))
        for partition in tuple(getattr(term,"wick_partitions",())):
            for group in partition:
                if len(group)==2:
                    left=occurrences[group[0]][0];right=occurrences[group[1]][0]
                    pairs.add(tuple(sorted((str(left),str(right)))))
    return tuple(sorted(pairs))


def minimal_covariance_nodes(planner,nodes,aliases=None):
    """Minimum exact set of block columns covering all requested blocks."""
    nodes=tuple(map(str,nodes)); aliases=dict(aliases or {})
    pairs=tuple(sorted({tuple(sorted(aliases.get(x,x) for x in pair))
                        for pair in covariance_node_pairs(planner)}))
    if not pairs:return (),pairs
    mandatory={a for a,b in pairs if a==b}
    candidates=[x for x in nodes if x not in mandatory]
    for count in range(len(candidates)+1):
        for choice in itertools.combinations(candidates,count):
            selected=mandatory|set(choice)
            if all(a in selected or b in selected for a,b in pairs):
                return tuple(x for x in nodes if x in selected),pairs
    raise RuntimeError("covariance dependency cover is inconsistent")


def inventory(planner,nodes,modes,aliases=None):
    selected,pairs=minimal_covariance_nodes(planner,nodes,aliases)
    degree=max((len(getattr(x,"coordinate_occurrences",())) for x in getattr(planner,"terms",())),default=0)
    value={"source_rhs":1,"edge_rhs_per_pivot":int(modes),
           "selected_covariance_nodes":selected,"covariance_node_pairs":pairs,
           "minimal_covariance_rhs":len(selected)*int(modes),"polynomial_degree":degree,
           "term_count":len(tuple(getattr(planner,"terms",())))}
    encoded=json.dumps(value,sort_keys=True,default=str).encode();value["identity"]=hashlib.sha256(encoded).hexdigest()
    return value


def cached_inventory(runtime,planner,nodes,modes,aliases=None):
    cache=getattr(runtime,"gaussian_workload_inventory_cache",None)
    if cache is None:
        cache={};runtime.gaussian_workload_inventory_cache=cache
    key=(id(planner),tuple(map(str,nodes)),int(modes),tuple(sorted((aliases or {}).items())))
    value=cache.get(key)
    if value is None:value=cache.setdefault(key,inventory(planner,nodes,modes,aliases))
    return value


class SelectedCovariance:
    """Exact covariance block accessor backed only by selected inverse columns."""
    def __init__(self,actions,columns,nodes,modes,aliases=None):
        self.actions=np.asarray(actions,complex);self.columns=tuple(map(int,columns));self.nodes=tuple(map(str,nodes));self.modes=int(modes)
        self.aliases=dict(aliases or {})
        self._column_position={column:i for i,column in enumerate(self.columns)}

    def __getitem__(self, batch_slice):
        if self.actions.ndim != 3:
            raise TypeError("only batched covariance supports batch slicing")
        return type(self)(self.actions[batch_slice], self.columns, self.nodes, self.modes, self.aliases)

    def block(self,left,right):
        left=self.aliases.get(str(left),str(left));right=self.aliases.get(str(right),str(right));li=self.nodes.index(left);ri=self.nodes.index(right);m=self.modes
        right_columns=range(ri*m,(ri+1)*m)
        if all(x in self._column_position for x in right_columns):
            pos=[self._column_position[x] for x in right_columns]
            return self.actions[...,li*m:(li+1)*m,:][...,pos]
        left_columns=range(li*m,(li+1)*m)
        if all(x in self._column_position for x in left_columns):
            pos=[self._column_position[x] for x in left_columns]
            return self.actions[...,ri*m:(ri+1)*m,:][...,pos].swapaxes(-1,-2)
        raise KeyError("requested covariance block was not selected")


@dataclass
class DispatchProvenance:
    counters:dict=field(default_factory=dict)
    detailed:bool=False
    records:list=field(default_factory=list)
    def record(self,record):
        key=(record.get("requested_backend"),record.get("selected_backend"),record.get("structural_reason"))
        self.counters[key]=self.counters.get(key,0)+1
        if self.detailed:self.records.append(dict(record))


def normalize_backend(value):
    value=AUTO if value is None else str(value).strip().lower()
    if value not in PUBLIC_BACKENDS:raise ValueError("unsupported gaussian_backend %r"%value)
    return value


def batch_backend(requested, row_count, runtime, compiled):
    """Choose the existing batch algorithm before scheduling physical rows.

    A process task must not change this decision merely by subdividing a batch.
    Scalar/short-time safety fallbacks remain owned by the Gaussian evaluator.
    """
    if requested == AUTO and row_count >= 32 and int(getattr(runtime, 'n_modes', 0)) <= 6:
        # Keep independent-mode batches eligible for the compact chain solver.
        # A coupled surface elsewhere in the molecule does not affect this path.
        from .gaussian.surfaces import DiagonalHarmonicSurface
        path = getattr(compiled, 'path', None)
        if path is not None and all(isinstance(runtime.surfaces[str(edge.surface)],
                                               DiagonalHarmonicSurface)
                                    for edge in path.propagations):
            return AUTO
        return G0
    return requested


def select_backend(requested, chain_order):
    """Select solely from an exact quadratic-block chain (or its absence)."""
    requested = normalize_backend(requested)
    if requested == G0:
        return G0
    if chain_order is not None:
        return G4
    if requested == G4:
        from .gaussian.block_chain import BlockChainIneligible
        raise BlockChainIneligible("NON_CHAIN_GRAPH")
    return G0


__all__ = ("AUTO", "G4", "G0", "PUBLIC_BACKENDS", "POLICY_VERSION",
    "GaussianBackend", "normalize_selected_backend", "covariance_node_pairs",
    "minimal_covariance_nodes", "inventory", "cached_inventory",
    "SelectedCovariance", "DispatchProvenance", "normalize_backend",
    "select_backend")
