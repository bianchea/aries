import numpy as np
import symengine as se

from .tensor_expr import TensorExpr


def create_map(addend, out_indices):
    indices = set(out_indices)
    for _, idx_list in addend:
        indices.update(idx_list)

    equiv_map = {s: [] for s in indices}
    detailed_map = {s: [] for s in indices}

    for s in out_indices:
        positions = tuple(i for i, val in enumerate(out_indices) if val == s)
        equiv_map[s].append(("", positions))
        detailed_map[s].append(("", positions, 0))

    tensor_counts = {}
    for tensor_name, idx_list in addend:
        tensor_counts[tensor_name] = tensor_counts.get(tensor_name, 0) + 1
        positions_by_index = {}
        for pos, idx in enumerate(idx_list):
            positions_by_index.setdefault(idx, []).append(pos)
        for idx, pos_list in positions_by_index.items():
            equiv_map[idx].append((tensor_name, tuple(pos_list)))
            detailed_map[idx].append(
                (tensor_name, tuple(pos_list), tensor_counts[tensor_name])
            )

    equiv_map = sorted(tuple(sorted(equiv_map[idx])) for idx in equiv_map)
    detailed_map = sorted(tuple(sorted(detailed_map[idx])) for idx in detailed_map)
    return tuple(equiv_map), tuple(detailed_map)


def are_really_equivalent(detailed_map_1, detailed_map_2):
    assumptions = {}
    for contraction1, contraction2 in zip(detailed_map_1, detailed_map_2):
        local_assumptions = {}
        for name1, idx1, id1 in contraction1:
            local_assumptions[(name1, id1)] = set()
            for name2, idx2, id2 in contraction2:
                if name1 == name2 and idx1 == idx2:
                    local_assumptions[(name1, id1)].add(id2)
        for key, id_set in local_assumptions.items():
            if key in assumptions:
                assumptions[key] &= id_set
                if not assumptions[key]:
                    return False
            else:
                assumptions[key] = id_set
    return True


def find_unique(out_indices, eq_groups):
    result = []
    for eq_group in eq_groups:
        unique_mappings = {}
        for addend, coeff in eq_group:
            _, detailed_map = create_map(addend, out_indices)
            for unique_map in unique_mappings:
                if are_really_equivalent(unique_map, detailed_map):
                    unique_mappings[unique_map][1] += coeff
                    break
            else:
                unique_mappings[detailed_map] = [addend, coeff]
        result.extend(unique_mappings.values())
    return result


class SymEnginePolynomial:
    """Small SymEngine wrapper for symbolic tensor-polynomial manipulations."""

    def __init__(self, expression=None):
        if expression is None:
            self.expression = se.Integer(0)
        else:
            self.expression = expression

    @classmethod
    def from_addends(cls, addends):
        poly = cls()
        poly.addends = addends
        return poly

    @classmethod
    def from_monomial(cls, name, *subscripts):
        symbol_name = f"{name}___{'___'.join(map(str, subscripts))}"
        return cls(se.Symbol(symbol_name))

    def __add__(self, other):
        if isinstance(other, SymEnginePolynomial):
            return SymEnginePolynomial(self.expression + other.expression)
        return SymEnginePolynomial(self.expression + other)

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        if isinstance(other, SymEnginePolynomial):
            return SymEnginePolynomial(self.expression * other.expression)
        return SymEnginePolynomial(self.expression * other)

    def __rmul__(self, other):
        return self * other

    def __pow__(self, other):
        return SymEnginePolynomial(self.expression**other)

    def __neg__(self):
        return SymEnginePolynomial(-self.expression)

    def __sub__(self, other):
        if isinstance(other, SymEnginePolynomial):
            return SymEnginePolynomial(self.expression - other.expression)
        return SymEnginePolynomial(self.expression - other)

    def __rsub__(self, other):
        return SymEnginePolynomial(other - self.expression)

    def copy(self):
        return SymEnginePolynomial(self.expression)

    @property
    def addends(self):
        expanded = se.expand(self.expression)
        addends = {}

        if expanded == 0:
            return {}

        if expanded.func == se.Add:
            args = expanded.args
        else:
            args = [expanded]

        for term in args:
            coeff = 1.0

            if term.is_Mul:
                term_args = term.args
                new_term_args = []
                for arg in term_args:
                    if arg.is_Number:
                        coeff *= float(arg)
                    else:
                        new_term_args.append(arg)
                term_factors = new_term_args
            elif term.is_Number:
                coeff = float(term)
                term_factors = []
            else:
                term_factors = [term]

            term_key = []
            for factor in term_factors:
                if factor.is_Pow:
                    base, exp = factor.args
                    count = int(exp)
                    sym = base
                else:
                    sym = factor
                    count = 1

                parts = str(sym).split("___")
                name = parts[0]
                subscripts = tuple(
                    int(p) if p.lstrip("-").isdigit() else p for p in parts[1:]
                )

                for _ in range(count):
                    term_key.append((name, subscripts))

            term_key = tuple(sorted(term_key))
            if term_key in addends:
                addends[term_key] += coeff
            else:
                addends[term_key] = coeff

        return addends

    @addends.setter
    def addends(self, value):
        new_expr = 0
        for term, coeff in value.items():
            term_expr = coeff
            for name, subscripts in term:
                symbol_name = f"{name}___{'___'.join(map(str, subscripts))}"
                term_expr *= se.Symbol(symbol_name)
            new_expr += term_expr
        self.expression = new_expr

    @classmethod
    def quick_sum(cls, items):
        if not items:
            return cls(se.Integer(0))
        return cls(sum((item.expression for item in items), se.Integer(0)))

    def substitute(self, tensors=None, subscripts=None, sort_indices=None):
        if tensors is None:
            tensors = {}
        if subscripts is None:
            subscripts = {}

        subs_dict = {}
        for sym in self.expression.free_symbols:
            parts = str(sym).split("___")
            name = parts[0]
            ss = parts[1:]

            new_name = tensors.get(name, name)

            def _map_subscript(token):
                if token in subscripts:
                    return subscripts[token]
                if token.lstrip("-").isdigit():
                    token_int = int(token)
                    if token_int in subscripts:
                        return subscripts[token_int]
                return token

            new_ss = [_map_subscript(s) for s in ss]

            if sort_indices and new_name in sort_indices:
                new_ss = sorted(new_ss)

            new_symbol_name = f"{new_name}___{'___'.join(new_ss)}"
            if new_symbol_name != str(sym):
                subs_dict[sym] = se.Symbol(new_symbol_name)

        if subs_dict:
            return SymEnginePolynomial(self.expression.subs(subs_dict))
        return self

    def symmetrize(self, *tensors_names):
        subs_dict = {}
        for sym in self.expression.free_symbols:
            parts = str(sym).split("___")
            name = parts[0]
            if name in tensors_names:
                ss = parts[1:]
                new_ss = sorted(ss)
                new_symbol_name = f"{name}___{'___'.join(new_ss)}"
                if new_symbol_name != str(sym):
                    subs_dict[sym] = se.Symbol(new_symbol_name)

        if subs_dict:
            self.expression = self.expression.subs(subs_dict)

    def simplify(self, *out_indices, tol=1e-8, n_threads=1):
        self.expression = se.expand(self.expression)

        current_addends = self.addends

        if not current_addends:
            return

        temp_poly = SubScriptedPolynomial.from_addends(current_addends)
        temp_poly.simplify(*out_indices, tol=tol, n_threads=n_threads)

        self.addends = temp_poly.addends

    def __str__(self):
        return str(self.expression)

    def to_tensor_expr(self, *idx):
        return TensorExpr.from_addends(self.addends, out_indices=idx)


class SubScriptedPolynomial:

    def __init__(self, name, *subscripts, prefactor=1.0) -> None:
        self.addends = {((name, tuple(subscripts)),): prefactor}

    def __repr__(self) -> str:
        result = []
        for term, prefactor in self.addends.items():
            monomial = " * ".join([f"{name}_{ss}" for name, ss in term])
            result.append(f"{prefactor} * {monomial}")
        return "\n + ".join(result)

    @classmethod
    def from_addends(cls, addends):
        einten = object.__new__(SubScriptedPolynomial)
        einten.addends = addends.copy()
        return einten

    @classmethod
    def quick_sum(cls, addends):
        result = {}
        for addend in addends:
            for term, prefactor in addend.addends.items():
                if term in result:
                    result[term] += prefactor
                    if abs(result[term]) < 1e-6:
                        del result[term]
                else:
                    result[term] = prefactor
        return cls.from_addends(result)

    def copy(self):
        return SubScriptedPolynomial.from_addends(self.addends)

    def __add__(self, other):
        if isinstance(other, (int, float, complex)) and abs(other) < 1e-6:
            return self.copy()
        elif isinstance(other, SubScriptedPolynomial):
            result = self.copy()
            for term, prefactor in other.addends.items():
                if term in result.addends:
                    result.addends[term] += prefactor
                    if abs(result.addends[term]) < 1e-6:
                        del result.addends[term]
                else:
                    result.addends[term] = prefactor
            return result
        else:
            raise NotImplemented

    def __radd__(self, other):
        return self + other

    def __neg__(self):
        return -1 * self

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if isinstance(other, (int, float, complex)):
            addends = {}
            for term, prefactor in self.addends.items():
                addends[term] = prefactor * other
            return SubScriptedPolynomial.from_addends(addends)
        elif isinstance(other, SubScriptedPolynomial):
            addends = {}
            for self_term, self_prefactor in self.addends.items():
                for other_term, other_prefactor in other.addends.items():
                    addends[self_term + other_term] = self_prefactor * other_prefactor
            return SubScriptedPolynomial.from_addends(addends)
        else:
            raise NotImplemented

    def __rmul__(self, other):
        return self * other

    def __pow__(self, other):
        if isinstance(other, int):
            result = 1.0
            for _ in range(other):
                result *= self
            return result
        else:
            raise NotImplemented

    def to_tensor_expr(self, *idx):
        return TensorExpr.from_addends(self.addends, out_indices=idx)

    def substitute(self, tensors=None, subscripts=None, sort_indices=set()):
        if tensors is None:
            tensors = {}
        if subscripts is None:
            subscripts = {}
        addends = {}
        for term, prefactor in self.addends.items():
            new_term = []
            for name, ss in term:
                new_ss = tuple([subscripts.get(s, s) for s in ss])
                name = tensors.get(name, name)
                if name in sort_indices:
                    new_ss = tuple(sorted(new_ss))
                new_term.append((name, new_ss))
            addends[tuple(new_term)] = addends.get(tuple(new_term), 0.0) + prefactor
        return SubScriptedPolynomial.from_addends(addends)

    def symmetrize(self, *tensors_names):
        addends = {}
        for term, prefactor in self.addends.items():
            new_term = []
            for name, ss in term:
                if name in tensors_names:
                    ss = tuple(sorted(ss))
                new_term.append((name, ss))
            addends[tuple(new_term)] = addends.get(tuple(new_term), 0.0) + prefactor
        self.addends = addends

    def simplify(self, *out_indices, tol=1e-8, n_threads=1):
        mapping = {}
        detailed_mapping = {}
        for addend in self.addends:
            eq_map, norm_map = create_map(addend, out_indices)
            mapping[addend] = eq_map
            detailed_mapping[addend] = norm_map

        combined = {}
        for addend, coeff in self.addends.items():
            a_map = mapping[addend]
            combined.setdefault(a_map, []).append((addend, coeff))

        combined = sorted(combined.values(), key=lambda x: len(x), reverse=True)
        results = [find_unique(out_indices, combined)]

        new_addends = {}
        for unique_addends in results:
            for addend, coeff in unique_addends:
                if abs(coeff) > tol:
                    new_addends[addend] = coeff
        self.addends = new_addends


class Monomial:
    def __init__(self, name):
        self.name = name

    def __getitem__(self, ss):
        if not isinstance(ss, tuple):
            ss = (ss,)
        return SymEnginePolynomial.from_monomial(self.name, *ss)
