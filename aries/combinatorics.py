"""Small combinatorial utilities shared by symbolic and numeric kernels."""


def generate_perfect_matchings(indices):
    """Yield every perfect pairing of an even-length sequence of indices."""

    if not indices:
        yield []
        return

    first = indices[0]
    rest = indices[1:]
    for index, partner in enumerate(rest):
        remaining = rest[:index] + rest[index + 1 :]
        for tail in generate_perfect_matchings(remaining):
            yield [(first, partner)] + tail


__all__ = ["generate_perfect_matchings"]
