"""Parser for the molecular pathway language.

Parsing produces only :mod:`pathway_syntax` values. It does not inspect a
molecular model, infer field signs, generate pathways, or lower numerics.
Measurement and acquisition belong to :mod:`acquisition_parser`.
"""
from __future__ import annotations

import re

from .pathway_syntax import (
    AmplitudeState,
    AmplitudeStep,
    FieldUse,
    PathwaySpec,
    PathwaySyntaxError,
    PropertyUse,
    ResponseStep,
)

_NAME = r"[A-Za-z_][A-Za-z0-9_.:]*"
_PAIR = re.compile(r"\|\s*(%s)\s*><\s*(%s)\s*\|" % (_NAME, _NAME))
_BOUNDARY = r"[A-Za-z0-9_.:-]+"
_AMP_STATE = re.compile(r"\|\s*(%s)(?:\s*;\s*(%s))?\s*>" % (_NAME, _BOUNDARY))
_USE = re.compile(r"(%s)(?:\s*\[([^]]*)\])?" % _NAME)


def field_use(token: str) -> FieldUse:
    token = token.strip()
    sign = None
    if token.endswith(("+", "-", "*")):
        suffix, token = token[-1], token[:-1].strip()
        sign = 1 if suffix == "+" else -1
    if not re.fullmatch(_NAME, token):
        raise PathwaySyntaxError(f"invalid field occurrence {token!r}")
    return FieldUse(token, sign)


def property_use(text: str, side: str | None = None) -> PropertyUse:
    # A signed bare name is an event reference. Its field/observation binding
    # is resolved by strict-INI preparation, never guessed from its spelling.
    if re.fullmatch(rf"{_NAME}[+-]", text.strip()):
        event = field_use(text)
        return PropertyUse(event.name, side=side, observation=event)
    match = _USE.fullmatch(text.strip())
    if not match:
        raise PathwaySyntaxError(f"invalid property use {text.strip()!r}")
    fields = (tuple(field_use(item) for item in match.group(2).split(",")
                    if item.strip()) if match.group(2) is not None else ())
    return PropertyUse(match.group(1), fields, side)


def _consume(pattern, text, position, expected):
    match = pattern.match(text, position)
    if not match:
        raise PathwaySyntaxError(
            f"expected {expected} near {text[position:position + 32]!r}")
    return match, match.end()


def _parse_response(mode: str, text: str, source: str) -> PathwaySpec:
    before_readout = text.split("=>")
    if len(before_readout) != 2:
        raise PathwaySyntaxError(
            "response path requires exactly one => readout")
    chain, readout_text = before_readout
    readout = property_use(readout_text)
    pair, position = _consume(_PAIR, chain, 0, "initial |ket><bra| state")
    current, steps = (pair.group(1), pair.group(2)), []
    arrow = re.compile(r"\s*--\s*(?:(K|B)\s+)?(.+?)\s*-->\s*", re.S)
    while chain[position:].strip():
        match, position = _consume(arrow, chain, position, "property arrow")
        side = {"K": "ket", "B": "bra"}.get(match.group(1))
        use = property_use(match.group(2), side)
        pair, position = _consume(_PAIR, chain, position, "state after property")
        after = (pair.group(1), pair.group(2))
        steps.append(ResponseStep(current, use, after))
        current = after
    if not steps:
        raise PathwaySyntaxError("response path requires at least one vertex")
    return PathwaySpec("response", mode, tuple(steps), readout, source)


def _parse_amplitude(mode: str, text: str, source: str) -> PathwaySpec:
    state, position = _consume(_AMP_STATE, text, 0, "initial amplitude state")
    current = AmplitudeState(state.group(1), state.group(2))
    steps = []
    arrow = re.compile(r"\s*--\s*(.+?)\s*-->\s*", re.S)
    while text[position:].strip():
        match, position = _consume(arrow, text, position,
                                   "amplitude property arrow")
        use = property_use(match.group(1))
        state, position = _consume(_AMP_STATE, text, position, "amplitude state")
        after = AmplitudeState(state.group(1), state.group(2))
        steps.append(AmplitudeStep(current, use, after))
        current = after
    if not steps:
        raise PathwaySyntaxError(
            "amplitude path requires a property application")
    if steps[0].before.boundary is None or steps[-1].after.boundary is None:
        raise PathwaySyntaxError(
            "amplitude path requires initial and final boundary labels")
    return PathwaySpec("amplitude", mode, tuple(steps), None, source)


def parse_pathway(source: str) -> PathwaySpec:
    source_str = str(source).strip()
    if not source_str:
        raise PathwaySyntaxError("pathway string cannot be empty")

    if "@" in source_str:
        raise PathwaySyntaxError(
            "pathway must not contain '@'; acquisition is specified as the second positional argument")
    if "contrast(" in source_str.lower():
        raise PathwaySyntaxError(
            "embedded 'contrast(...)' is not permitted; acquisition combinations belong in the acquisition string")
    if re.search(r";\s*[A-Za-z_][A-Za-z0-9_]*\s*\(", source_str):
        raise PathwaySyntaxError(
            "inline experiment clauses like '; D(...)' or '; laser(...)' are not part of pathway syntax")

    if re.match(r"^(amplitude|response)\s*:", source_str, re.IGNORECASE):
        raise PathwaySyntaxError(
            "pathway must start with |state> or |ket><bra|")

    if _PAIR.match(source_str):
        mode = "exact" if re.search(r"--\s*(?:K|B)\s+", source_str) else "response"
        return _parse_response(mode, source_str, source_str)
    elif _AMP_STATE.match(source_str):
        mode = "amplitude"
        return _parse_amplitude(mode, source_str, source_str)
    else:
        raise PathwaySyntaxError(
            "pathway must start with |state> or |ket><bra|; prefixes and "
            "inline experiment clauses are not part of the spectroscopy syntax")


def parse_electronic_pair(text: str) -> tuple[str, str]:
    match = _PAIR.fullmatch(str(text).strip())
    if not match:
        raise PathwaySyntaxError("electronic state must be |ket><bra|")
    return match.group(1), match.group(2)


__all__ = (
    "parse_pathway",
    "parse_electronic_pair",
    "field_use",
    "property_use",
)
