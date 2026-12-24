"""Wick partitions and direct tensor contraction planning."""

import math
from dataclasses import dataclass, replace
from typing import Tuple
import numpy as np
from .graph import (
    CoefficientFactor,
)
from .moments import (
    _constant_expansion_term,
)


def _coordinate_occurrences(coordinate_factors):
    occurrences = []
    for factor in coordinate_factors:
        occurrences.extend((factor.node, factor.slot) for _ in range(factor.power))
    return tuple(occurrences)


def _wick_partitions(indices):
    """Return all singleton/pair partitions for Gaussian raw moments."""

    indices = tuple(indices)
    if not indices:
        return ((),)
    first = indices[0]
    rest = indices[1:]
    partitions = []
    for tail in _wick_partitions(rest):
        partitions.append(((first,),) + tail)
    for position, partner in enumerate(rest):
        remaining = rest[:position] + rest[position + 1 :]
        for tail in _wick_partitions(remaining):
            partitions.append(((first, partner),) + tail)
    return tuple(partitions)


def _combine_wick_partitions(occurrences):
    """Enumerate multiset Wick structures, not permutations of equal slots.

    Removing the first occurrence leaves either a singleton or a pair with
    one of the remaining types. The number of available partners supplies
    the exact multiplicity. Memoization is local to this symbolic reduction.
    """
    from functools import lru_cache
    types = tuple(dict.fromkeys(occurrences))
    positions = tuple(tuple(i for i,item in enumerate(occurrences) if item == key)
                      for key in types)
    @lru_cache(None)
    def expand(counts):
        if not any(counts): return (((),1),)
        first = next(i for i,n in enumerate(counts) if n)
        remaining = list(counts); remaining[first] -= 1
        result = {}
        for groups,scale in expand(tuple(remaining)):
            key = tuple(sorted(((first,),)+groups))
            result[key] = result.get(key,0)+scale
        for partner,count in enumerate(remaining):
            if count:
                rest = remaining.copy(); rest[partner] -= 1
                for groups,scale in expand(tuple(rest)):
                    key = tuple(sorted((tuple(sorted((first,partner))),)+groups))
                    result[key] = result.get(key,0)+count*scale
        return tuple(result.items())
    combined = []
    for groups,multiplicity in expand(tuple(map(len,positions))):
        used = [0]*len(types); partition = []
        for group in groups:
            pair = []
            for kind in group:
                pair.append(positions[kind][used[kind]]);used[kind]+=1
            partition.append(tuple(pair))
        combined.append((tuple(partition),multiplicity))
    return tuple(combined)


def _raw_wick_count(degree):
    previous,current = 1,1
    for n in range(2,degree+1): previous,current=current,current+(n-1)*previous
    return current


@dataclass(frozen=True)
class DirectContractionTerm:
    coefficient_factors: Tuple[CoefficientFactor, ...]
    coordinate_occurrences: Tuple[Tuple[str, str], ...]
    wick_partitions: Tuple[Tuple[Tuple[int, ...], ...], ...]
    wick_multiplicities: Tuple[int, ...]
    output_indices: Tuple[str, ...]
    output_id: str
    scale: complex = 1.0 + 0.0j
    coordinate_maps: tuple = ()


@dataclass(frozen=True)
class _BoundWickContraction:
    """Insertion-local scalar network; no dense Gaussian moments are stored."""
    static: tuple
    dynamic: tuple
    output_labels: tuple
    output_slots: tuple
    scales: tuple
    assignment_axis: bool
    constant: object
    scalar_key: tuple
    batch_key: tuple
    batch_label: int
    fixed_indices: tuple = ()
    dynamic_access: tuple = ()


def _build_affine_projection(terms, coefficients, modes):
    """Move exact single-axis coefficient rows into affine Gaussian variables.

    Repeated/coupled nuclear labels and inseparable tensors decline. No rank
    approximation is made; the reduced observable uses the same Wick compiler.
    """
    directions={};constants={};lookups={};replacements={};pending=[]
    for term in terms:
        slots={f.slot:f for f in term.coordinate_factors}
        if len(slots)!=len(term.coordinate_factors) or any(f.power!=1 or f.slot in term.output_indices for f in slots.values()):return None
        covered=set();factors=[]
        for f in term.coefficient_factors:
            active=[x for x in f.indices if x in slots]
            if len(active)>1:return None
            if not active:factors.append(f);continue
            slot=active[0]
            if f.indices.count(slot)!=1 or slot in covered:return None
            covered.add(slot);coordinate=slots[slot];node=coordinate.node
            array=np.asarray(coefficients[f.array_ref],complex)
            if f.conjugate:array=array.conj()
            axis=f.indices.index(slot)
            if array.shape[axis]!=modes:return None
            rows=np.moveaxis(array,axis,-1);shape=rows.shape[:-1];rows=rows.reshape(-1,modes)
            shift=np.zeros(len(rows),complex)
            if coordinate.coordinate_map:
                matrix,delta=(coefficients[ref] for ref in coordinate.coordinate_map)
                shift=rows@delta;rows=rows@matrix
            ids=[];node_rows=directions.setdefault(node,[]);node_c=constants.setdefault(node,[]);lookup=lookups.setdefault(node,{})
            for row,c in zip(rows,shift):
                key=(row.tobytes(),complex(c))
                if key not in lookup:lookup[key]=len(node_rows);node_rows.append(row);node_c.append(c)
                ids.append(lookup[key])
            key=(node,f.array_ref,f.conjugate,coordinate.coordinate_map,axis)
            if key not in replacements:replacements[key]=(f'__projected_{len(replacements)}',shape,axis,ids)
            ref=replacements[key][0];factors.append(replace(f,array_ref=ref,conjugate=False))
        if covered!=set(slots):return None
        pending.append(replace(term,coefficient_factors=tuple(factors),coordinate_factors=tuple(replace(f,coordinate_map=None) for f in term.coordinate_factors)))
    width=max(map(len,directions.values()),default=0)
    # The independent-mode batch kernel also uses this layout for the
    # three Cartesian dipole components of one- to three-mode systems.
    if not width or width > max(modes, 3):return None
    bound=dict(coefficients)
    for ref,shape,axis,ids in replacements.values():
        selector=np.zeros((len(ids),width),complex);selector[np.arange(len(ids)),ids]=1.
        bound[ref]=np.moveaxis(selector.reshape(shape+(width,)),-1,axis)
    clone=DirectGaussianContractionPlanner(pending)
    clone.bind(bound,width)
    vectors={};offsets={}
    for node,rows in directions.items():
        vectors[node]=np.zeros((modes,width),complex);vectors[node][:,:len(rows)]=np.array(rows).T
        offsets[node]=np.zeros(width,complex);offsets[node][:len(rows)]=constants[node]
    return dict(planner=clone,coefficients=bound,width=width,vectors=vectors,offsets=offsets)


def _project_affine_mean(layout,mean,nodes,modes):
    return np.concatenate([layout['vectors'][node].T@mean[i*modes:(i+1)*modes]+layout['offsets'][node]
        if node in layout['vectors'] else np.zeros(layout['width'],complex) for i,node in enumerate(nodes)])


def _project_mode_diagonal_actions(layout, covariance, scale, nodes, modes, selected):
    """Contract diagonal covariance blocks with exact affine directions.

    Covariance contains A_scaled^-1 S e_node for each selected node, with
    independent modes sharing a RHS. Multiplying by the left scale recovers
    the physical mode-diagonal covariance before both property projections.
    Leading time-batch axes are optional; transposes are never conjugated.
    """
    vectors = layout['vectors']; width = layout['width']
    actions = scale[..., :, None]*covariance
    prefix = actions.shape[:-2]
    return np.concatenate([
        np.concatenate([vectors[node].T @ (
            actions[...,i*modes:(i+1)*modes,j,None]*vectors[right])
            for j,right in enumerate(selected)],axis=-1)
        if node in vectors else np.zeros(prefix+(width,width*len(selected)),complex)
        for i,node in enumerate(nodes)],axis=-2)


@dataclass(frozen=True)
class _ProjectedMoments:
    mean: np.ndarray
    covariance: object
    layout: dict


class DirectGaussianContractionPlanner:
    """Contract Wick-expanded Gaussian moments directly into outputs.

    This planner keeps moments in their Gaussian raw-moment form, expanding each
    moment into products of means and covariance blocks only after coefficient
    tensors and output labels are known.  That avoids materializing high-rank
    moment tensors such as ``M[h, p, q]`` when the final contraction can be
    written as a handful of lower-rank ``einsum`` calls.
    """

    def __init__(self, algebra_terms, output_coefficients=None):
        self._algebra_terms = tuple(algebra_terms)
        algebra_terms = self._algebra_terms
        self._projection = False
        terms = []
        self.maximum_local_coordinate_power = max((
            int(factor.power) for term in algebra_terms
            for factor in term.coordinate_factors), default=0)
        for term in algebra_terms:
            occurrences = _coordinate_occurrences(term.coordinate_factors)
            # Coefficient symmetries are not known until binding. Do not
            # enumerate unsimplified partitions only to discard them later.
            terms.append(
                DirectContractionTerm(
                    term.coefficient_factors,
                    occurrences,
                    (), (),
                    term.output_indices,
                    term.output_id,
                    term.scale,
                    tuple(f.coordinate_map for f in term.coordinate_factors for _ in range(f.power)),
                )
            )
        self.terms = tuple(terms)
        self._unbound_terms = self.terms
        self.requires_covariance = any(len(t.coordinate_occurrences)>=2 for t in self.terms)
        self.required_covariance_pairs = tuple(sorted({tuple(sorted((left[0],right[0])))
            for term in self.terms for j,left in enumerate(term.coordinate_occurrences)
            for right in term.coordinate_occurrences[j+1:]}))
        self._einsum_path_cache = {}
        self._compiled_steps = {}
        self._networks = ()
        self._constant_outputs = None
        self._bound_coefficients = None
        self._bound_n_modes = None
        self.contraction_diagnostics = {}
        self._bound_output_coefficients = None
        self.output_ids = tuple(dict.fromkeys(
            term.output_id for term in self.terms))
        self._multi_output_groups = ()
        self.multi_output_diagnostics = {
            "output_count": len(self.output_ids),
            "structural_contraction_groups": 0,
            "batched_contraction_groups": 0,
            "contraction_calls_per_closure": 0,
            "prebound_coefficient_bytes": 0,
            "optimized": False,
        }
        if output_coefficients is not None and len(self.output_ids) > 1:
            self.terms = self._coefficient_symmetric_terms(output_coefficients)
            self._prepare_multi_output_groups(output_coefficients)

    @staticmethod
    def _compile_steps(operands, output, static_count, batch_label=None):
        # With no summed index, this is a broadcast product/diagonal gather.
        # One einsum writes the unavoidable output directly; a greedy chain
        # only allocates intermediate outer products and adds Python calls.
        if set(x for _, labels in operands for x in labels) == set(output):
            symbols = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
            expression = ','.join(''.join(symbols[i] for i in labels)
                                  for _, labels in operands)
            expression += '->' + ''.join(symbols[i] for i in output)
            return ((tuple(range(len(operands))), expression, ()),)
        args = []
        for array, labels in operands:
            args.extend((array, labels))
        # The largest operand is already unavoidable input/output storage.
        # Avoid a greedy path whose intermediate exceeds that storage budget.
        limit = max((np.size(array) for array, _ in operands), default=1)
        path = np.einsum_path(*args, output, optimize=('greedy', int(limit)))[0]
        layout = list(operands)
        carries_coefficients = [j < static_count for j in range(len(layout))]
        steps = []
        for selected in path[1:]:
            selected = tuple(selected)
            labels = DirectGaussianContractionPlanner._step_output_labels(layout, selected, output)
            # Never form a high-rank tensor solely from Gaussian operands.
            # Contract it directly with its coefficients instead.
            if (not any(carries_coefficients[j] for j in selected) and
                    sum(label != batch_label for label in labels) > 2):
                selected = tuple(range(len(layout)))
                steps.append((selected, tuple(v[1] for v in layout), tuple(output)))
                break
            static_result = any(carries_coefficients[j] for j in selected)
            carries_coefficients = [v for j,v in enumerate(carries_coefficients) if j not in selected]+[static_result]
            steps.append((selected, tuple(layout[j][1] for j in selected), labels))
            shape = {label: size for array, indices in layout
                     for label, size in zip(indices, np.shape(array))}
            layout = [v for j, v in enumerate(layout) if j not in selected]
            layout.append((np.broadcast_to(0., tuple(shape[x] for x in labels)), labels))
        # Integer-label einsum syntax is parsed anew on every call. Compile
        # its equivalent string and surviving operand positions once, keeping
        # exactly the same contraction path and summation order.
        symbols = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
        compiled = []
        count = len(operands)
        for selected, indices, labels in steps:
            expression = ','.join(''.join(symbols[i] for i in group)
                                  for group in indices)
            expression += '->' + ''.join(symbols[i] for i in labels)
            retained = tuple(i for i in range(count) if i not in selected)
            compiled.append((selected, expression, retained))
            count = len(retained) + 1
        return tuple(compiled)

    @staticmethod
    def _execute_steps(operands, output, steps):
        arrays = [a for a, _ in operands]
        for selected, expression, retained in steps:
            value = np.einsum(expression, *(arrays[j] for j in selected),
                              optimize=False)
            arrays = [arrays[j] for j in retained] + [value]
        return arrays[0]

    def _coefficient_symmetric_terms(self, coefficients):
        """Group Wick products only under exact coefficient permutations.

        Nonsymmetric tensors retain independent labels. This never replaces
        a coefficient by a symmetrized approximation or changes its values.
        """
        terms = []
        for term in self._unbound_terms:
            occurrences = term.coordinate_occurrences
            slots = {}
            for (node, slot), frame in zip(occurrences, term.coordinate_maps):
                slots.setdefault(slot, set()).add((node,frame))
            rename = {}; next_group = 0
            for factor in term.coefficient_factors:
                array = np.asarray(coefficients[factor.array_ref])
                remaining = [j for j, slot in enumerate(factor.indices)
                             if slot in slots and len(slots[slot]) == 1 and
                             factor.indices.count(slot) == 1 and
                             sum(slot in f.indices for f in term.coefficient_factors)==1]
                while remaining:
                    anchor = remaining.pop(0); group = [anchor]
                    for axis in tuple(remaining):
                        if (slots[factor.indices[anchor]] == slots[factor.indices[axis]] and
                                array.shape[anchor] == array.shape[axis] and
                                np.array_equal(array, np.swapaxes(array,anchor,axis))):
                            group.append(axis); remaining.remove(axis)
                    if len(group)>1:
                        for axis in group: rename[factor.indices[axis]] = f'__symmetry_{next_group}'
                        next_group += 1
            grouped = tuple((node,rename.get(slot,slot),frame)
                            for (node,slot),frame in zip(occurrences,term.coordinate_maps))
            wick = _combine_wick_partitions(grouped)
            term = replace(term, wick_partitions=tuple(p for p,m in wick),
                           wick_multiplicities=tuple(m for p,m in wick))
            terms.append(term)
        return tuple(terms)

    def bind(self, coefficients, n_modes):
        """Bind coefficient data and compile scalar/batched networks before propagation.

        This cache belongs to this molecular kernel, never to a global registry.
        Coefficients are immutable prepared input. Runtime replacement of the
        coefficient mapping explicitly rebinds the networks.
        """
        if coefficients is self._bound_coefficients and n_modes == self._bound_n_modes:
            return
        from time import perf_counter
        start = perf_counter()
        for term in self._unbound_terms:
            for frame in term.coordinate_maps:
                if frame and (np.shape(coefficients[frame[0]]) != (n_modes,n_modes) or
                              np.shape(coefficients[frame[1]]) != (n_modes,)):
                    raise ValueError("coordinate frame matrix/shift dimensions do not match molecular modes")
        self.terms = self._coefficient_symmetric_terms(coefficients)
        self._multi_output_groups = ()
        if len(self.output_ids) > 1:
            self._prepare_multi_output_groups(coefficients)
        groups = self._multi_output_groups
        bound_arrays = {}
        if not groups:
            groups = []
            for term in self.terms:
                for partition, multiplicity in zip(term.wick_partitions, term.wick_multiplicities):
                    labels = {}
                    factors = []
                    for f in term.coefficient_factors:
                        key = (f.array_ref, f.conjugate)
                        if key not in bound_arrays:
                            array = np.asarray(coefficients[f.array_ref], complex)
                            bound_arrays[key] = array.conj() if f.conjugate else array
                        array = bound_arrays[key]
                        if array.ndim != len(f.indices):
                            raise ValueError('coefficient rank does not match algebra indices')
                        factors.append((array, tuple(self._labels_for(f.indices, labels))))
                    for _, slot in term.coordinate_occurrences:
                        self._labels_for((slot,), labels)
                    groups.append(dict(term=term, partition=partition, factor_operands=tuple(factors),
                        slot_labels=labels, output_labels=tuple(self._labels_for(term.output_indices, labels)),
                        has_output_axis=False, output_slots=(self.output_ids.index(term.output_id),),
                        scales=(term.scale*multiplicity,)))
        networks = []
        static_seconds = 0.; static_bytes = 0; static_count = 0
        shared_static = {}
        for index, group in enumerate(groups):
            term = group.get('term') or self.terms[group['term_index']]
            factors = list(group['factor_operands']); dynamic = []
            for pair in group['partition']:
                occurrences = tuple((*term.coordinate_occurrences[j], term.coordinate_maps[j]) for j in pair)
                symbolic = tuple(dict.fromkeys(slot for _, slot, _ in occurrences))
                dynamic.append((occurrences, tuple(group['slot_labels'][x] for x in symbolic)))
            # Exact identity coefficients identify two index labels. Eliminate
            # them before planning rather than multiplying by the same identity
            # at every molecular tuple (notably after affine projection). Keep
            # identities linking two output axes: they impose a visible delta.
            output_axes = set(group['output_labels'])
            if group['has_output_axis']:
                output_axes.add(group['batch_label'])
            while True:
                candidate = None
                for position, (array, labels) in enumerate(factors):
                    if (array.ndim != 2 or array.shape[0] != array.shape[1]
                            or labels[0] == labels[1]
                            or all(label in output_axes for label in labels)):
                        continue
                    # An isolated identity sums to a dimension/ones tensor;
                    # there must be another operand carrying the merged axis.
                    connected = any(set(labels).intersection(other_labels)
                                    for i, (_, other_labels) in enumerate(factors)
                                    if i != position) or any(
                                        set(labels).intersection(other_labels)
                                        for _, other_labels in dynamic)
                    if not connected:
                        continue
                    if np.array_equal(array, np.eye(array.shape[0], dtype=array.dtype)):
                        keep, remove = labels
                        if remove in output_axes:
                            keep, remove = remove, keep
                        candidate = position, keep, remove
                        break
                if candidate is None:
                    break
                position, keep, remove = candidate
                factors = [(array, tuple(keep if x == remove else x for x in labels))
                           for i, (array, labels) in enumerate(factors) if i != position]
                dynamic = [(occurrences, tuple(keep if x == remove else x for x in labels))
                           for occurrences, labels in dynamic]
            # Exact single-support nuclear tensors are mode selectors, not
            # dense contractions. Preserve their optical tensor unchanged.
            fixed = {}
            dynamic_labels = {x for _, labels in dynamic for x in labels}
            reduced_factors = []
            for array, labels in factors:
                nuclear_axes = tuple(j for j,label in enumerate(labels) if label in dynamic_labels and label not in group['output_labels'])
                other_axes = tuple(j for j in range(array.ndim) if j not in nuclear_axes)
                if nuclear_axes:
                    support = np.any(array != 0, axis=other_axes) if other_axes else array != 0
                    if np.count_nonzero(support)==1:
                        support_index = np.unravel_index(np.argmax(support),support.shape)
                        indices = dict(zip(nuclear_axes,support_index))
                        pins = {labels[j]:int(k) for j,k in indices.items()}
                        if len(pins)==len(indices) and all(label not in fixed or fixed[label]==k for label,k in pins.items()):
                            fixed.update(pins)
                            array = array[tuple(indices.get(j,slice(None)) for j in range(array.ndim))]
                            labels = tuple(label for j,label in enumerate(labels) if j not in indices)
                reduced_factors.append((array,labels))
            factors = [(array[tuple(fixed.get(label,slice(None)) for label in labels)],
                        tuple(label for label in labels if label not in fixed))
                       for array,labels in reduced_factors]
            output = tuple(group['output_labels'])
            if group['has_output_axis']:
                output = (group['batch_label'],) + output
            # Deduplicate immutable factor tuples without merging unequal data.
            key = tuple((id(a), labels) for a, labels in factors)
            if key in shared_static:
                factors = list(shared_static[key])
            else:
                t = perf_counter()
                # Contract static-only connected subgraphs if the result does
                # not grow relative to their inputs. Keep dynamic labels alive.
                while len(factors) > 1:
                    context = factors + [(np.broadcast_to(0., (n_modes,)*sum(x not in fixed for x in labels)), tuple(x for x in labels if x not in fixed))
                                         for _, labels in dynamic]
                    sizes = {label: size for a, labs in context
                             for label, size in zip(labs, a.shape)}
                    candidate = None
                    for i in range(len(factors)):
                        for j in range(i+1, len(factors)):
                            if not set(factors[i][1]) & set(factors[j][1]):
                                continue
                            labels = self._step_output_labels(context, (i,j), output)
                            size = math.prod(sizes[x] for x in labels)
                            if size <= max(factors[i][0].size, factors[j][0].size):
                                candidate = (i,j,labels); break
                        if candidate is not None: break
                    if candidate is None: break
                    i,j,labels = candidate
                    value = np.einsum(factors[i][0], factors[i][1], factors[j][0], factors[j][1], labels)
                    factors = [v for k,v in enumerate(factors) if k not in (i,j)] + [(value,labels)]
                    static_count += 1; static_bytes += value.nbytes
                shared_static[key] = tuple(factors)
                static_seconds += perf_counter()-t
            constant = None
            scalar_key = ('prepared_wick', index, False)
            batch_key = ('prepared_wick', index, True)
            labels_used = {x for _, labels in factors for x in labels} | {x for _, labels in dynamic for x in labels} | set(output)
            batch_label = max(labels_used, default=-1)+1
            if not dynamic:
                args = []
                for array, labels in factors: args.extend((array, labels))
                constant = np.einsum(*args, output, optimize=True) if args else np.asarray(1.+0j)
                static_count += 1; static_bytes += constant.nbytes
            else:
                prototype = factors + [(np.broadcast_to(0., (n_modes,)*sum(x not in fixed for x in labels)), tuple(x for x in labels if x not in fixed)) for _, labels in dynamic]
                self._compiled_steps[scalar_key] = self._compile_steps(prototype, output, len(factors))
                batched = factors + [(np.broadcast_to(0., (32,)+(n_modes,)*sum(x not in fixed for x in labels)), (batch_label,)+tuple(x for x in labels if x not in fixed))
                                     for _, labels in dynamic]
                self._compiled_steps[batch_key] = self._compile_steps(batched, (batch_label,)+output, len(factors), batch_label)
            access = []
            for occurrences, labels in dynamic:
                key = (tuple((node, frame) for node, _, frame in occurrences), len(labels))
                selector = tuple(fixed.get(label, slice(None)) for label in labels)
                remaining = tuple(label for label in labels if label not in fixed)
                access.append((occurrences, labels, key, selector, remaining,
                               (batch_label,) + remaining, any(label in fixed for label in labels)))
            networks.append(_BoundWickContraction(tuple(factors), tuple(dynamic), output,
                tuple(group['output_slots']), tuple(group['scales']), group['has_output_axis'],
                constant, scalar_key, batch_key, batch_label, tuple(sorted(fixed.items())),
                tuple(access)))
        self._networks = tuple(networks)
        self._constant_outputs = None
        if all(n.constant is not None for n in networks):
            self._constant_outputs = {}
            for network in networks:
                for j,slot in enumerate(network.output_slots):
                    name = self.output_ids[slot]
                    value = network.constant[j] if network.assignment_axis else network.constant
                    self._constant_outputs[name] = self._constant_outputs.get(name,0)+network.scales[j]*value
        self._bound_coefficients = coefficients; self._bound_n_modes = n_modes
        self._projection = False
        self.contraction_diagnostics = dict(networks=len(networks),
            wick_terms=sum(len(t.wick_partitions) for t in self.terms),
            original_wick_terms=sum(_raw_wick_count(len(t.coordinate_occurrences)) for t in self._unbound_terms),
            dynamic_calls_per_batch=sum(bool(n.dynamic) for n in networks),
            static_precontractions=static_count,
            exact_mode_selector_indices=sum(len(n.fixed_indices) for n in networks), static_intermediate_bytes=static_bytes,
            static_seconds=static_seconds, planning_seconds=perf_counter()-start,
            bound_coefficient_bytes=sum(a.nbytes for a in {id(a):a for n in networks for a,_ in n.static}.values()),
            maximum_dynamic_rank=2, materialized_moment_tensors=0)

    def affine_projection(self):
        """Exact affine-factor space, or None for an inseparable observable."""
        if self._projection is False:
            self._projection = _build_affine_projection(
                self._algebra_terms, self._bound_coefficients, self._bound_n_modes)
        return self._projection

    def _execute_bound(self, mean, covariance, normalization, coefficients, nodes, n_modes,
                       node_aliases=None, batched=False):
        self.bind(coefficients, n_modes)
        if self._constant_outputs is not None:
            return {name: normalization*value for name,value in self._constant_outputs.items()}
        offsets = {node: i*n_modes for i,node in enumerate(nodes)}
        for alias,target in dict(node_aliases or {}).items(): offsets[str(alias)] = offsets[str(target)]
        blocks = {}; outputs = {}
        for network in self._networks:
            operands = list(network.static)
            for occurrences, labels, key, selector, remaining, batch_indices, selected in network.dynamic_access:
                # Slot spelling is irrelevant to Gaussian block sharing.
                if key not in blocks:
                    if len(occurrences) == 1:
                        node, _, frame = occurrences[0]
                        block = self._node_block(offsets,n_modes,node)
                        value = mean[...,block]
                        if frame:
                            matrix, shift = (coefficients[ref] for ref in frame)
                            value = np.einsum('ij,...j->...i',matrix,value)+shift
                    else:
                        left, right = occurrences
                        if batched and isinstance(covariance,np.ndarray):
                            value = covariance[..., self._node_block(offsets,n_modes,left[0]),
                                                      self._node_block(offsets,n_modes,right[0])]
                        elif batched and hasattr(covariance, "block"):
                            value = covariance.block(left[0], right[0])
                        elif batched:
                            value = np.stack([self._covariance_operand(c,offsets,n_modes,
                                (left[0],'left'),(right[0],'right'))[0] for c in covariance])
                        else:
                            value = self._covariance_operand(covariance,offsets,n_modes,
                                (left[0],'left'),(right[0],'right'))[0]
                        if left[2]: value = np.einsum('ij,...jk->...ik',coefficients[left[2][0]],value)
                        if right[2]: value = np.einsum('...ij,kj->...ik',value,coefficients[right[2][0]])
                        if len(labels)==1: value=np.diagonal(value,axis1=-2,axis2=-1)
                    blocks[key] = value
                value = blocks[key]
                if selected:
                    value = value[((slice(None),)+selector if batched else selector)]
                operands.append((value, batch_indices if batched else remaining))
            if network.constant is not None:
                value = network.constant
                if batched: value = np.broadcast_to(value, (len(normalization),)+value.shape)
            else:
                value = self._contract(network.batch_key if batched else network.scalar_key, operands,
                    ((network.batch_label,)+network.output_labels if batched else network.output_labels))
            for j,slot in enumerate(network.output_slots):
                item = (np.take(value,j,axis=int(batched)) if network.assignment_axis else value)
                norm = np.asarray(normalization)
                if batched: norm = norm.reshape((len(norm),)+(1,)*(item.ndim-1))
                item = network.scales[j]*norm*item
                output_id = self.output_ids[slot]
                outputs[output_id] = outputs.get(output_id,0)+item
        return outputs

    @staticmethod
    def _labels_for(indices, label_map):
        labels = []
        for index in indices:
            if index not in label_map:
                label_map[index] = len(label_map)
            labels.append(label_map[index])
        return labels

    @staticmethod
    def _node_block(node_offsets, n_modes, node):
        start = node_offsets[str(node)]
        return slice(start, start + n_modes)

    def _mean_operand(self, mean, node_offsets, n_modes, occurrence):
        node, slot = occurrence
        block = self._node_block(node_offsets, n_modes, node)
        return mean[block], (slot,)

    def _covariance_operand(self, covariance, node_offsets, n_modes, left, right):
        if covariance is None:
            raise ValueError("contracted Gaussian term requires covariance data")
        if hasattr(covariance, "block"):
            block = np.asarray(covariance.block(left[0], right[0]), complex)
            if left[1] == right[1]:
                return np.diag(block), (left[1],)
            return block, (left[1], right[1])
        left_node, left_slot = left
        right_node, right_slot = right
        left_block = self._node_block(node_offsets, n_modes, left_node)
        right_block = self._node_block(node_offsets, n_modes, right_node)
        if left_slot == right_slot:
            return np.diag(covariance[left_block, right_block]), (left_slot,)
        return covariance[left_block, right_block], (left_slot, right_slot)

    def _wick_operands(self, term, partition, mean, covariance, node_offsets, n_modes):
        operands = []
        for group in partition:
            if len(group) == 1:
                array, labels = self._mean_operand(
                    mean,
                    node_offsets,
                    n_modes,
                    term.coordinate_occurrences[group[0]],
                )
            elif len(group) == 2:
                array, labels = self._covariance_operand(
                    covariance,
                    node_offsets,
                    n_modes,
                    term.coordinate_occurrences[group[0]],
                    term.coordinate_occurrences[group[1]],
                )
            else:
                raise ValueError("Wick partitions contain only singletons and pairs")
            operands.append((array, labels))
        return operands

    @staticmethod
    def _step_output_labels(operands, selected, output_labels):
        selected_set = set(selected)
        outside_labels = set()
        for index, (_array, labels) in enumerate(operands):
            if index in selected_set:
                continue
            outside_labels.update(labels)

        selected_labels = []
        for index in selected:
            for label in operands[index][1]:
                if label not in selected_labels:
                    selected_labels.append(label)

        keep = set(output_labels) | outside_labels
        result = [label for label in output_labels if label in keep and label in selected_labels]
        for label in selected_labels:
            if label in keep and label not in result:
                result.append(label)
        return tuple(result)

    @staticmethod
    def _execute_path(operand_pairs, output_labels, path):
        operands = [(array, tuple(labels)) for array, labels in operand_pairs]
        output_labels = tuple(output_labels)
        for selected in path[1:]:
            selected = tuple(selected)
            result_labels = DirectGaussianContractionPlanner._step_output_labels(
                operands,
                selected,
                output_labels,
            )
            args = []
            for index in selected:
                array, labels = operands[index]
                args.extend([array, labels])
            value = np.einsum(*args, result_labels, optimize=False)
            selected_set = set(selected)
            operands = [
                operand
                for index, operand in enumerate(operands)
                if index not in selected_set
            ]
            operands.append((value, result_labels))

        if len(operands) != 1:
            args = []
            for array, labels in operands:
                args.extend([array, labels])
            return np.einsum(*args, output_labels, optimize=False)
        array, labels = operands[0]
        if labels == output_labels:
            return array
        return np.einsum(array, labels, output_labels, optimize=False)

    def _contract(self, cache_key, operand_pairs, output_labels):
        if cache_key in self._compiled_steps:
            return self._execute_steps(operand_pairs, output_labels, self._compiled_steps[cache_key])
        operands = []
        for array, labels in operand_pairs:
            operands.extend([array, labels])
        path = self._einsum_path_cache.get(cache_key)
        if path is None:
            path = np.einsum_path(*operands, output_labels, optimize=True)[0]
            self._einsum_path_cache[cache_key] = path
        return self._execute_path(operand_pairs, output_labels, path)

    @staticmethod
    def _multi_output_structure(term, partition):
        return (
            tuple((tuple(factor.indices), bool(factor.conjugate))
                  for factor in term.coefficient_factors),
            tuple(term.coordinate_occurrences),
            tuple(term.coordinate_maps),
            tuple(tuple(group) for group in partition),
            tuple(term.output_indices),
        )

    def _prepare_multi_output_groups(self, coefficients):
        """Compile compatible algebra heads onto an output assignment axis.

        The key contains only contraction structure. Coefficient references
        and output identities are deliberately excluded; different coefficient
        arrays are stacked on a leading output axis when their shapes agree.
        The resulting immutable operands are prepared once with the merged
        calculation, not rebuilt at every time point.
        """
        by_structure = {}
        total_term_partitions = 0
        for term_index, term in enumerate(self.terms):
            for partition_index, (partition, multiplicity) in enumerate(zip(
                    term.wick_partitions, term.wick_multiplicities)):
                total_term_partitions += 1
                structure = self._multi_output_structure(term, partition)
                shape_signature = tuple(
                    tuple(np.shape(coefficients[factor.array_ref]))
                    for factor in term.coefficient_factors)
                key = (structure, shape_signature)
                per_output = by_structure.setdefault(key, {})
                per_output.setdefault(term.output_id, []).append(
                    (term_index, partition_index, int(multiplicity)))

        if not any(sum(bool(items) for items in per_output.values()) > 1
                   for per_output in by_structure.values()):
            self.multi_output_diagnostics.update({
                "structural_contraction_groups": len(by_structure),
                "optimization_fallback": (
                    "no compatible multi-output contraction structure"),
            })
            return

        output_slots = {output_id: index
                        for index, output_id in enumerate(self.output_ids)}
        groups = []
        prepared_arrays = {}
        prepared_stacks = {}
        represented = 0
        for per_output in by_structure.values():
            count = max((len(items) for items in per_output.values()), default=0)
            for occurrence in range(count):
                selected = [
                    (output_id, per_output[output_id][occurrence])
                    for output_id in self.output_ids
                    if len(per_output.get(output_id, ())) > occurrence
                ]
                if not selected:
                    continue
                term_indices = tuple(item[1][0] for item in selected)
                partition_indices = tuple(item[1][1] for item in selected)
                multiplicities = tuple(item[1][2] for item in selected)
                term = self.terms[term_indices[0]]
                partition = term.wick_partitions[partition_indices[0]]
                selected_output_ids = tuple(item[0] for item in selected)
                selected_slots = tuple(output_slots[item]
                                       for item in selected_output_ids)
                label_map = {}
                factor_operands = []
                has_output_axis = False
                for factor_index, factor in enumerate(term.coefficient_factors):
                    factors = tuple(
                        self.terms[index].coefficient_factors[factor_index]
                        for index in term_indices)
                    references = tuple(item.array_ref for item in factors)
                    for reference in references:
                        key = (reference, factor.conjugate)
                        if key not in prepared_arrays:
                            array = np.asarray(coefficients[reference], dtype=complex)
                            prepared_arrays[key] = array.conj() if factor.conjugate else array
                    arrays = tuple(prepared_arrays[(reference,factor.conjugate)]
                                   for reference in references)
                    if any(array.ndim != len(factor.indices)
                           for array in arrays):
                        raise ValueError(
                            "coefficient rank does not match algebra indices")
                    if any(array.shape != arrays[0].shape for array in arrays[1:]):
                        raise ValueError(
                            "structurally grouped coefficient shapes disagree")
                    labels = tuple(self._labels_for(factor.indices, label_map))
                    varies_by_output = (len(arrays) > 1 and
                                        len(set(references)) > 1)
                    if varies_by_output:
                        key = (references, factor.conjugate)
                        if key not in prepared_stacks:
                            prepared_stacks[key] = np.stack(arrays, axis=0)
                        array = prepared_stacks[key]
                        factor_operands.append((array, (-999, *labels)))
                        has_output_axis = True
                    else:
                        array = arrays[0]
                        factor_operands.append((array, labels))

                for _node, slot in term.coordinate_occurrences:
                    self._labels_for((slot,), label_map)
                output_labels = tuple(self._labels_for(
                    term.output_indices, label_map))
                batch_label = len(label_map) if has_output_axis else None
                if has_output_axis:
                    factor_operands = [
                        (array, tuple(batch_label if label == -999 else label
                                      for label in labels))
                        for array, labels in factor_operands
                    ]
                slot_labels = {
                    slot: label_map[slot]
                    for _node, slot in term.coordinate_occurrences
                }
                groups.append({
                    "term_index": term_indices[0],
                    "partition_index": partition_indices[0],
                    "partition": partition,
                    "output_ids": selected_output_ids,
                    "output_slots": selected_slots,
                    "factor_operands": tuple(factor_operands),
                    "slot_labels": slot_labels,
                    "output_labels": output_labels,
                    "batch_label": batch_label,
                    "has_output_axis": has_output_axis,
                    "scales": tuple(
                        self.terms[index].scale * multiplicity
                        for index, multiplicity in zip(
                            term_indices, multiplicities)),
                })
                represented += len(selected)

        batched_groups = sum(len(group["output_slots"]) > 1
                             for group in groups)
        if represented != total_term_partitions or not batched_groups:
            self.multi_output_diagnostics.update({
                "structural_contraction_groups": len(groups),
                "batched_contraction_groups": batched_groups,
                "optimization_fallback": (
                    "no compatible multi-output contraction structure"
                    if not batched_groups else
                    "structural term/partition inventory was incomplete"),
            })
            return

        self._multi_output_groups = tuple(groups)
        self._bound_output_coefficients = coefficients
        self.multi_output_diagnostics.update({
            "structural_contraction_groups": len(groups),
            "batched_contraction_groups": batched_groups,
            "contraction_calls_per_closure": sum(
                bool(group["factor_operands"] or group["partition"])
                for group in groups),
            "prebound_coefficient_bytes": sum(array.nbytes for array in
                {id(a):a for a in (*prepared_arrays.values(), *prepared_stacks.values())}.values()),
            "optimized": True,
        })

    def execute(
            self, mean, covariance, normalization, coefficients, nodes,
            n_modes, node_aliases=None):
        if isinstance(covariance, _ProjectedMoments):
            layout=covariance.layout
            return layout["planner"].execute(covariance.mean,covariance.covariance,
                normalization,layout["coefficients"],nodes,layout["width"],node_aliases)
        return self._execute_bound(mean, covariance, normalization, coefficients,
                                   nodes, n_modes, node_aliases)

    def execute_batch(self, mean, covariance, normalization, coefficients, nodes,
                      n_modes, node_aliases=None):
        """Bounded vectorized Wick contractions; coefficients have no time axis."""
        normalization = np.asarray(normalization, complex)
        self.bind(coefficients,n_modes)
        if self._constant_outputs is not None:
            return {name:normalization.reshape((-1,)+(1,)*np.ndim(value))*value
                    for name,value in self._constant_outputs.items()}
        # A contraction call is bounded independently of the caller's batch size.
        outputs = {}
        for start in range(0, len(normalization), 128):
            stop = min(start+128, len(normalization))
            values = self._execute_bound(mean[start:stop],
                None if covariance is None else covariance[start:stop],
                normalization[start:stop], coefficients, nodes, n_modes, node_aliases, True)
            for name, value in values.items():
                if name not in outputs:
                    outputs[name] = np.empty((len(normalization),)+value.shape[1:],complex)
                outputs[name][start:stop] = value
        return outputs


def _boundary_expansion_group(boundary):
    if boundary.expansion_terms:
        return boundary.expansion_terms
    if boundary.kind == "ground":
        return (_constant_expansion_term(),)
    raise ValueError(
        "boundary %r of kind %r requires expansion_terms"
        % (boundary.boundary_id, boundary.kind)
    )


def _expansion_groups_for_path(path):
    groups = []
    for boundary in path.boundaries:
        groups.append(_boundary_expansion_group(boundary))
    for interaction in path.interactions:
        groups.append(interaction.expansion_terms)
    for propagation in path.propagations:
        for insertion in propagation.perturbations:
            groups.append(insertion.expansion_terms)
    for insertion in path.propagation_insertions:
        groups.append(insertion.expansion_terms)
    return tuple(groups)
