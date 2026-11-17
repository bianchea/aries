def normalize_transition_states(initial_state, final_state):
    """Pad states to equal length and drop common leading zero pairs."""
    initial = tuple(initial_state)
    final = tuple(final_state)

    size = max(len(initial), len(final))
    initial += (0,) * (size - len(initial))
    final += (0,) * (size - len(final))

    first_active = 0
    while first_active < size and initial[first_active] == 0 and final[first_active] == 0:
        first_active += 1

    if first_active:
        initial = initial[first_active:]
        final = final[first_active:]

    return initial, final


def classify_transition(initial_state, final_state):
    initial, final = normalize_transition_states(initial_state, final_state)
    active_pairs = [(i, f) for i, f in zip(initial, final) if i != f]

    if not active_pairs:
        return "elastic"

    deltas = [f - i for i, f in active_pairs]
    initial_active = [i for i, _ in active_pairs]

    if len(active_pairs) == 1:
        delta = deltas[0]
        if delta == 1:
            return "fundamental" if initial_active[0] == 0 else "hot_band"
        if delta > 1:
            return "overtone" if initial_active[0] == 0 else "hot_overtone"
        return "general_transition"

    if all(delta == 1 for delta in deltas):
        if all(value == 0 for value in initial_active):
            return "combination"
        return "hot_combination"

    return "general_transition"


def format_state_tag(state):
    state = tuple(state)
    return "0" if len(state) == 0 else "_".join(str(value) for value in state)


def build_transition_wrapper_name(
    prefix,
    initial_state,
    final_state,
    transition_class=None,
):
    initial, final = normalize_transition_states(initial_state, final_state)
    transition_class = transition_class or classify_transition(initial, final)
    return (
        f"{prefix}_{transition_class}"
        f"_i{format_state_tag(initial)}"
        f"_f{format_state_tag(final)}"
    )
