import numpy as np
import symengine as se

from .combinatorics import generate_perfect_matchings
from .polynomial import SymEnginePolynomial


def _compute_gaussian_moment_addends(vars_dict, term_indices, cache, factor):
    """Compute addends for a Gaussian moment given term indices."""
    cache_key = ("addends", len(term_indices))
    if cache_key not in cache:
        prefactor = 1.0 / 2.0 ** (len(term_indices) // 2)
        addends = []
        for matching in generate_perfect_matchings(list(range(len(term_indices)))):
            tmp = prefactor
            for i1, i2 in matching:
                i1, i2 = sorted((i1, i2))
                tmp *= vars_dict["tmp"][i1, i2, "time"]
            addends.append(tmp)
        cache[cache_key] = addends

    result = []
    for t in cache[cache_key]:
        tensors = {"tmp": factor}
        subscripts = {i: q[0] for i, q in enumerate(term_indices)}
        result.append(
            t.substitute(tensors=tensors, subscripts=subscripts, sort_indices=[factor])
        )
    return result


def integrate_Q_and_P(Q_order, P_order, vars_dict, cache):
    if (Q_order, P_order) in cache:
        return cache[Q_order, P_order]

    u = vars_dict["u"]
    w = vars_dict["w"]
    eta = vars_dict["eta"]

    integrand = 1.0
    for i_Q in range(Q_order):
        ss = f"Q{i_Q}"
        integrand *= w[ss] + u[ss] - 0.5 * eta[ss, "time"]
    for t_P in range(P_order):
        ss = f"P{t_P}"
        integrand *= w[ss] - u[ss] - 0.5 * eta[ss, "time"]

    if isinstance(integrand, float):
        return integrand

    integral = []
    for addend, prefactor in integrand.addends.items():
        u_indices = []
        w_indices = []
        eta_indices = []
        for name, ss in addend:
            if name == "u":
                u_indices.append(ss)
            elif name == "w":
                w_indices.append(ss)
            else:
                eta_indices.append(ss)

        if len(u_indices) % 2 != 0 or len(w_indices) % 2 != 0:
            continue

        eta_terms = prefactor
        for i in eta_indices:
            eta_terms *= eta[i]

        u_addends = []
        w_addends = []
        for factor, addends_list, term in (
            ("D_inv", w_addends, w_indices),
            ("C_inv", u_addends, u_indices),
        ):
            if len(term) == 0:
                continue
            addends_list += _compute_gaussian_moment_addends(
                vars_dict, term, cache, factor
            )

        if u_addends and w_addends:
            for u_addend in u_addends:
                for w_addend in w_addends:
                    integral.append(u_addend * w_addend * eta_terms)
        elif u_addends:
            for u_addend in u_addends:
                integral.append(u_addend * eta_terms)
        elif w_addends:
            for w_addend in w_addends:
                integral.append(w_addend * eta_terms)
        else:
            integral.append(eta_terms)

    integral = SymEnginePolynomial.quick_sum(integral)
    cache[Q_order, P_order] = integral
    return integral
