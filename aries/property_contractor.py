from .transition_states import normalize_transition_states


_PROPERTY_FACTORS = {
    "dipole": ("dip", "ddip"),
    "quadrupole": ("quad", "dquad"),
    "magnetic_dipole": ("mdip", "dmdip"),
    "dipole_c": ("dip_c", "ddip_c"),
    "quadrupole_c": ("quad_c", "dquad_c"),
    "magnetic_dipole_c": ("mdip_c", "dmdip_c"),
}


class PropertyContractor:
    """Build symbolic Raman tensors for one vibrational transition."""

    def __init__(
        self, initial_state, final_state, n_threads, cache=None
    ):
        self.initial_state, self.final_state = normalize_transition_states(
            initial_state, final_state
        )
        self.n_threads = int(n_threads)
        self.cache = {} if cache is None else cache

    def _transition_equation(
        self, transitions, *, additional_initial=None, additional_final=None
    ):
        try:
            from .equation_generator import RamanEquationBuilder
        except ModuleNotFoundError as exc:
            if exc.name != "symengine":
                raise
            raise ImportError(
                "The symbolic backend requires SymEngine. Install it with "
                "pip install '.[symbolic]'."
            ) from exc
        builder = RamanEquationBuilder(self.n_threads)
        return builder.get_autocorrelation_function(
            self.initial_state,
            self.final_state,
            transitions,
            transitions,
            additional_initial=additional_initial,
            additional_final=additional_final,
        )

    def get_equation(self, property_a, property_b, *, include_ht=False):
        """Return the cached FC or FCHT tensor equation for a property pair."""
        try:
            factors_a = _PROPERTY_FACTORS[property_a]
            factors_b = _PROPERTY_FACTORS[property_b]
        except KeyError as exc:
            raise ValueError(f"unsupported transition property: {exc.args[0]}") from exc

        key = (
            self.initial_state,
            self.final_state,
            self.n_threads,
            property_a,
            property_b,
            bool(include_ht),
        )
        if key in self.cache:
            return self.cache[key]

        transitions = list(range(len(self.final_state)))
        output_indices = ("x", "y", *transitions)
        equation = (
            self._transition_equation(transitions)
            .mul_factor(factors_a[0], ("x",))
            .mul_factor(factors_b[0], ("y",))
            .with_out_indices(output_indices)
        )
        if include_ht:
            equation += (
                self._transition_equation(transitions, additional_final=["H"])
                .mul_factor(factors_a[1], ("x", "H"))
                .mul_factor(factors_b[0], ("y",))
                .with_out_indices(output_indices)
            )
            equation += (
                self._transition_equation(transitions, additional_initial=["T"])
                .mul_factor(factors_a[0], ("x",))
                .mul_factor(factors_b[1], ("y", "T"))
                .with_out_indices(output_indices)
            )
            equation += (
                self._transition_equation(
                    transitions, additional_initial=["T"], additional_final=["H"]
                )
                .mul_factor(factors_a[1], ("x", "H"))
                .mul_factor(factors_b[1], ("y", "T"))
                .with_out_indices(output_indices)
            )
        equation.simplify()
        self.cache[key] = equation
        return equation
