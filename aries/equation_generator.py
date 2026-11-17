import itertools
import math
import numpy as np
import symengine as se

from .combinatorics import generate_perfect_matchings
from .polynomial import (
    Monomial,
    SubScriptedPolynomial,
    SymEnginePolynomial,
)
from .tensor_expr import TensorExpr



class RamanEquationBuilder:
    """Construct symbolic autocorrelation tensor expressions for Raman bands."""

    def __init__(self, n_threads):
        self.n_threads = n_threads
        self.cache = {}
        self.vars = {
            "dip": Monomial("μ"),
            "J": Monomial("J"),
            "K": Monomial("K"),
            "SqrtOmega": Monomial("sqrt_omega_s0"),
            "ExpOmega": Monomial("exp_omega"),
            "D_inv": Monomial("D_inv"),
            "C_inv": Monomial("C_inv"),
            "tmp": Monomial("tmp"),
            "eta": Monomial("eta"),
            "P": Monomial("P"),
            "Q": Monomial("Q"),
            "u": Monomial("u"),
            "w": Monomial("w"),
            "I": Monomial("identity"),
            "prefactor": Monomial("prefactor"),
        }

    def _apply_additional_state_factors(self, polynomial, variable_name, indices):
        if indices is None:
            return polynomial, []

        extra_indices = []
        for index in indices:
            polynomial *= self.vars[variable_name][index]
            extra_indices.append(index)
        return polynomial, extra_indices

    @staticmethod
    def _build_transition_substitutions(final_state, i_transition):
        substitutions = {f"P{i}": f"Q{i}" for i in range(len(final_state) - 1)}
        substitutions.update({f"Q{p}": f"Qt_{i}" for i, p in enumerate(i_transition)})
        substitutions.update({f"P{p}": f"Qt_{i}" for i, p in enumerate(i_transition)})
        transition_indices = [f"Qt_{i}" for i in range(len(i_transition))]
        return substitutions, transition_indices

    def get_final_states(self, initial_state, transition):
        """
        Generate the final quantum states resulting from transitions applied to an initial quantum state.

        Parameters:
        ----------
        initial_quanta : list[int]
            Represents the initial quantum state. The structure is as follows:
            - []: Ground state (no quanta).
            - [1]: Fundamental band (first quantum state).
            - [1, 1]: Binary combination bands.
            - [2]: First overtone bands (second quantum level).

        transition : list[int]
            Represents the quantum transition to be applied. The structure is similar to `initial_quanta`:
            - [1]: Fundamental transitions.
            - [1, 1]: Binary combination band transitions.
            - [2]: First overtone transitions.

        Returns:
        -------
        [[int], [int], ...],
            A list of the states representing the quantum states resulting from the transition, and a list of the subscripts

        Examples:
        ---------
        The following table illustrates how transitions affect initial states:

        | Initial state | Transition | Final states           |
        -------------------------------------------------------
        | []            | [1]        | [[1]]                  |
        | [1]           | [1]        | [[1, 1], [2]]          |
        | [1, 1]        | [1]        | [[1, 1, 1], [2, 1]]    |
        | [2]           | [1]        | [[2, 1], [3]]          |
        | []            | [1, 1]     | [[1, 1]]               |
        | [1]           | [1, 1]     | [[1, 1, 1], [2, 1]]    |

        """

        if len(transition) > 1:
            raise NotImplementedError("Only single transitions are supported.")

        final_states = {initial_state + transition: [len(initial_state)]}
        for i in range(len(initial_state)):
            new_state = list(initial_state)
            new_state[i] += transition[0]
            idxs = np.argsort(new_state)
            new_state = tuple([new_state[i] for i in idxs])
            final_states[new_state] = [idxs[i]]

        return final_states

    def construct_state(self, var, quanta_to_convert, i_transition=None, initial=False):
        """
        ψₙ(x) = ¹/√(2ⁿ n!) (mω/πħ)^(1/4) e^(-mωx²/(2ħ)) Hₙ(√(mω/ħ) x),   n = 0, 1, 2, …
        we neglect the things that do not depend on n

        - the prefactor for each hermite is: ¹/√(2ⁿ n!)
        - the prefactor that depends on the degree of x is sqrt(m omega / hbar)

        the state are written in function of the electronic virtual state,
        so quanta written in function of the electronic ground should be converted to the virtual state
        with the Duschinsky's transformation
            Q_f = J Q_i + K
        if the state is already in the virtual state, the transformation is the identity
            Q_f = Q_i

        return also the final subscript (ss) for the state
        """
        SqrtOmega = self.vars["SqrtOmega"]
        I = self.vars["I"]
        J = self.vars["J"]
        exp_omega = self.vars["ExpOmega"]
        K = self.vars["K"]
        VAR = self.vars[var]

        state = 1.0
        n_local_transition = 0
        for i, order in enumerate(quanta_to_convert):

            ss = f"{var}{i}"
            if i_transition is not None and i in i_transition:
                ss = f"Qt_{n_local_transition}"
                n_local_transition += 1

            coeff = [0 if iq != order else 1 for iq in range(order + 1)]
            hermite = np.polynomial.hermite.herm2poly(coeff)

            tmp1 = 0.0
            for degree, prefactor in enumerate(hermite):

                if prefactor == 0.0:
                    continue

                tmp2 = prefactor / np.sqrt(2.0 ** (order) * math.factorial(order))

                if degree == 0:
                    tmp2 *= I[ss]
                for d in range(degree):
                    tmp2 *= VAR[ss] + K[ss]

                tmp1 += SqrtOmega[ss] ** degree * tmp2

            if initial:
                tmp1 *= exp_omega[ss, "time"] ** order

            state *= tmp1

        return state

    def new_integrate_Q_and_P(self, Q_order, P_order):
        from ._gaussian_integrator import integrate_Q_and_P
        return integrate_Q_and_P(Q_order, P_order, self.vars, self.cache)

    def integrate(self, transition):
        """Integrate symbolic P and Q Gaussian moments in a transition polynomial."""

        result = []
        for addend, prefactor in transition.addends.items():

            P_indices = []
            Q_indices = []
            new_addend = []
            for name, ss in addend:
                if name == "P":
                    P_indices.append(ss)
                elif name == "Q":
                    Q_indices.append(ss)
                else:
                    new_addend.append((name, ss))

            new_addend = {tuple(new_addend): prefactor}
            new_addend = SymEnginePolynomial.from_addends(new_addend)
            tmp = self.new_integrate_Q_and_P(len(Q_indices), len(P_indices))
            changes = {f"Q{i}": q[0] for i, q in enumerate(Q_indices)}
            changes.update({f"P{i}": p[0] for i, p in enumerate(P_indices)})
            if not isinstance(tmp, float):
                tmp = tmp.substitute(subscripts=changes)
            new_addend *= tmp

            result.append(new_addend)

        return result

    def get_autocorrelation_function(
        self,
        initial_state,
        final_state,
        i_transition,
        subscripts,
        additional_initial=None,
        additional_final=None,
    ):
        """
        i_transition is useful if we want to contract along some direction
        """

        if len(initial_state) != len(final_state):
            initial_state = initial_state + (0,) * (len(final_state) - len(initial_state))

        initial_state_sym = self.construct_state("P", initial_state, initial=True)
        final_state_sym = self.construct_state("Q", final_state, i_transition=i_transition)
        initial_state_sym, additional_initial_ss = self._apply_additional_state_factors(
            initial_state_sym, "P", additional_initial
        )
        final_state_sym, additional_final_ss = self._apply_additional_state_factors(
            final_state_sym, "Q", additional_final
        )
        additional_ss = additional_initial_ss + additional_final_ss

        term = self.integrate(initial_state_sym * final_state_sym)
        convert, transition_ss = self._build_transition_substitutions(
            final_state, i_transition
        )

        new_term = []
        for t in term:
            t = t.substitute(subscripts=convert)
            t *= self.vars["prefactor"]["time",]
            t.symmetrize("D_inv", "C_inv")
            t.simplify(*transition_ss, *additional_ss, n_threads=self.n_threads)
            new_term.append(t)

        term = SymEnginePolynomial.quick_sum(new_term)
        term.simplify(*transition_ss, *additional_ss, n_threads=self.n_threads)



        result = term.to_tensor_expr(*transition_ss, *additional_ss)
        result = result[*subscripts, *additional_ss]

        return result
