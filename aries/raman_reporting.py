"""Text rendering for direct Raman and RROA transition results."""

from .constants import cm_1_to_au


def print_transition(trans_indices, initial_state, final_state, output):
    initial_label = ""
    final_label = ""
    for index, mode in enumerate(trans_indices):
        if index:
            initial_label += "-"
            final_label += "-"
        initial_label += (
            "0^0" if initial_state[index] == 0 else f"{mode + 1}^{initial_state[index]}"
        )
        final_label += (
            "0^0" if final_state[index] == 0 else f"{mode + 1}^{final_state[index]}"
        )
    output(f"### Transition {initial_label} -> {final_label}")


def print_invariant(invariant, output):
    axes = {
        3: ["x", "y", "z"],
        6: ["xx", "yy", "zz", "xy", "xz", "yz"],
    }
    bra_labels = axes[invariant.shape[0]]
    ket_labels = axes[invariant.shape[1]]
    output("")
    output(
        "|" + "x".center(6) + "|" + "y".center(6) + "|"
        + "Real".center(12) + "|" + "Imaginary".center(12) + "|"
    )
    output(
        "|" + "-" * 6 + "|" + "-" * 6 + "|" + "-" * 12 + "|" + "-" * 12 + "|"
    )
    for ket in range(invariant.shape[1]):
        for bra in range(invariant.shape[0]):
            output(
                "|" + bra_labels[bra].center(6) + "|"
                + ket_labels[ket].center(6) + "|"
                + f"{invariant[bra, ket].real:+10.6f}".center(12) + "|"
                + f"{invariant[bra, ket].imag:+10.6f}".center(12) + "|"
            )
    output("")


def print_transition_result(
    invariants,
    trans_indices,
    initial_state,
    final_state,
    frequency,
    intensity,
    weight,
    *,
    temperature,
    print_tensors,
    output,
):
    """Render one transition and its already selected 2-D response tensors."""
    print_transition(trans_indices, initial_state, final_state, output)
    output(f" - Frequency:            {frequency / cm_1_to_au:7.2f} cm⁻¹")
    output(f" - Intensity:         {intensity:8.4e} cm³/mol/sr")
    if temperature is not None:
        output(f" - Boltzmann weight:  {weight:8.4e}")
    if print_tensors:
        for name, invariant in invariants.items():
            output(f" - Tensor {name}")
            print_invariant(invariant, output)
