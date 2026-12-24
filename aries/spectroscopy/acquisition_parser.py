"""Parser for the canonical acquisition grammar.

The acquisition grammar represents the sole acquisition recipe input:
    ACQUISITION := BASE_MEASUREMENT [ ':' TERMS ]
    BASE_MEASUREMENT := 'A' | '|A|2' | 'P' | 'P[' CHANNEL ']' | 'I[' CHANNEL ']' | 'dI[' CHANNEL ';' REFERENCE ']'
    TERMS := [LEADING_SIGN] TERM { SEPARATOR TERM }
    SEPARATOR := '+' | '-'
    TERM := [ COEFFICIENT [ '*' ] ] '(' [ ASSIGNMENTS ] ')'
    ASSIGNMENTS := ASSIGNMENT { ',' ASSIGNMENT }
    ASSIGNMENT := KEY '=' VALUE
"""
from __future__ import annotations

import math
import re

from .acquisition_syntax import (
    AcquisitionSpec,
    AcquisitionSyntaxError,
    Measurement,
    MeasurementPatch,
    WeightedMeasurementTerm,
    _VALID_POLARIZATIONS,
    _VALID_DIRECTIONS,
    _RESERVED_KEYS,
)

from .schema import SchemaError
from .signatures import parse_channel_expression as _parse_channel_expression

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BASE_RE = re.compile(
    r"^(A|\|A\|2|\|E\|2|Abs|E|P|C|I|dI)(?:\[([^];]+)(?:;([^]]+))?\])?(?:\((t|omega)\))?$",
    re.IGNORECASE,
)
_COEFF_RE = re.compile(
    r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$"
)


def parse_channel_expression(text: str) -> dict[str, int]:
    try:
        return _parse_channel_expression(text)
    except SchemaError as exc:
        raise AcquisitionSyntaxError(str(exc)) from exc


def _parse_base_measurement(text: str) -> Measurement:
    text = text.strip()

    # Check for empty brackets like P[] or dI[]
    if re.search(r"\[\s*\]", text):
        raise AcquisitionSyntaxError(f"channel expression in {text!r} cannot be empty")

    match = _BASE_RE.fullmatch(text)
    if not match:
        raise AcquisitionSyntaxError(f"invalid acquisition functional {text!r}")

    kind_raw, channel_raw, ref_raw = match.group(1), match.group(2), match.group(3)
    # Normalize kind
    kind = kind_raw.upper() if kind_raw.upper() in {'A','|A|2','P','C','I','E','|E|2'} else kind_raw
    if kind_raw.lower() == "di":
        kind = "dI"
    elif kind_raw.lower() == 'abs':
        kind = 'Abs'
    elif kind_raw.upper() in {'E', '|E|2'}:
        kind = kind_raw.upper()
    representation = {'t': 'time', 'omega': 'frequency'}.get((match.group(4) or '').lower())

    if kind == "C" and (channel_raw is not None or ref_raw is not None):
        raise AcquisitionSyntaxError("C does not accept field or channel arguments")

    if kind == "|A|2" and channel_raw == "radiative_e1_e1" and ref_raw is None:
        return Measurement(kind, physical_contract="radiative_e1_e1",representation=representation)

    if kind in {"A", "|A|2"}:
        if channel_raw is not None or ref_raw is not None:
            raise AcquisitionSyntaxError(f"amplitude measurement {kind} does not accept a channel specification")
        return Measurement(kind, representation=representation)

    channel = parse_channel_expression(channel_raw) if channel_raw else {}
    ref = ref_raw.strip() if ref_raw else None

    if kind == 'I' and channel_raw and ref is None and _IDENTIFIER.fullmatch(channel_raw.strip()):
        # A single identifier is a local-oscillator field, not a channel sum.
        ref, channel = channel_raw.strip(), {}

    if ref is not None and kind not in {'I','dI'}:
        raise AcquisitionSyntaxError(f'{kind} does not accept a reference field')

    if kind == "dI":
        if channel_raw is None or ref is None:
            raise AcquisitionSyntaxError(
                f"dI requires explicit [channel;reference] syntax; got {text!r}")
        if not _IDENTIFIER.fullmatch(ref):
            raise AcquisitionSyntaxError(f"invalid reference field identifier {ref!r} in dI")

    return Measurement(kind, channel, ref, representation=representation)


def _parse_patch(assignments_text: str) -> MeasurementPatch:
    text = assignments_text.strip()
    if not text:
        return MeasurementPatch()

    raw_items = text.split(",")
    seen_keys: set[str] = set()
    field_polarizations: dict[str, str] = {}
    field_directions: dict[str, str] = {}
    detector_pol: str | None = None
    detector_dir: str | None = None
    angle: float | None = None
    azimuth: float | None = None
    beam: str | None = None

    for raw in raw_items:
        item = raw.strip()
        if not item:
            raise AcquisitionSyntaxError(f"empty assignment in acquisition patch: {assignments_text!r}")
        if "=" not in item:
            raise AcquisitionSyntaxError(f"assignment requires 'key=value'; got {item!r}")
        key_raw, val_raw = item.split("=", 1)
        key, val = key_raw.strip(), val_raw.strip()
        if not key:
            raise AcquisitionSyntaxError(f"missing key in assignment {item!r}")
        if not val:
            raise AcquisitionSyntaxError(f"missing value for key {key!r} in {item!r}")
        if key in seen_keys:
            raise AcquisitionSyntaxError(f"duplicate assignment to {key!r} in acquisition patch")
        seen_keys.add(key)

        if key == "D":
            pol = val.upper()
            if pol not in _VALID_POLARIZATIONS:
                raise AcquisitionSyntaxError(
                    f"analyzer polarization must be one of {sorted(_VALID_POLARIZATIONS)}; got {val!r}")
            detector_pol = pol
        elif key == "D.direction":
            d = val.upper()
            if d not in _VALID_DIRECTIONS:
                raise AcquisitionSyntaxError(
                    f"detector direction must be one of {sorted(_VALID_DIRECTIONS)}; got {val!r}")
            detector_dir = d
        elif key == "angle":
            try:
                angle_val = float(val)
                if not math.isfinite(angle_val):
                    raise ValueError
            except ValueError:
                raise AcquisitionSyntaxError(f"scattering angle must be a finite real number; got {val!r}")
            angle = angle_val
        elif key == "azimuth":
            try:
                azimuth_val = float(val)
                if not math.isfinite(azimuth_val):
                    raise ValueError
            except ValueError:
                raise AcquisitionSyntaxError(f"reference-plane azimuth must be a finite real number; got {val!r}")
            azimuth = azimuth_val
        elif key == "beam":
            if not _IDENTIFIER.fullmatch(val):
                raise AcquisitionSyntaxError(f"beam identifier must be a valid role name; got {val!r}")
            beam = val
        elif key.endswith(".direction"):
            role = key[:-len(".direction")]
            if not _IDENTIFIER.fullmatch(role) or role in _RESERVED_KEYS:
                raise AcquisitionSyntaxError(f"invalid field direction key {key!r}")
            d = val.upper()
            if d not in _VALID_DIRECTIONS:
                raise AcquisitionSyntaxError(
                    f"field direction must be one of {sorted(_VALID_DIRECTIONS)}; got {val!r}")
            field_directions[role] = d
        else:
            if not _IDENTIFIER.fullmatch(key) or key in _RESERVED_KEYS:
                raise AcquisitionSyntaxError(f"unknown acquisition patch key {key!r}")
            pol = val.upper()
            if pol not in _VALID_POLARIZATIONS:
                raise AcquisitionSyntaxError(
                    f"field polarization must be one of {sorted(_VALID_POLARIZATIONS)}; got {val!r}")
            field_polarizations[key] = pol

    return MeasurementPatch(
        field_polarizations=field_polarizations,
        detector_polarization=detector_pol,
        detector_angle=angle,
        detector_reference_azimuth=azimuth,
        beam=beam,
        field_directions=field_directions,
        detector_direction=detector_dir,
    )


def _tokenize_terms(text: str) -> list[tuple[float, str]]:
    """Tokenize the terms section into a list of (coefficient, patch_content) tuples."""
    s = text.strip()
    if not s:
        raise AcquisitionSyntaxError("expected at least one acquisition term after ':'")

    pos = 0
    n = len(s)
    terms: list[tuple[float, str]] = []
    first = True

    while pos < n:
        # Skip leading whitespace
        while pos < n and s[pos].isspace():
            pos += 1
        if pos >= n:
            break

        # Check separator or leading sign
        sign = 1.0
        if s[pos] in "+-":
            sign = -1.0 if s[pos] == "-" else 1.0
            pos += 1
            while pos < n and s[pos].isspace():
                pos += 1
        elif not first:
            raise AcquisitionSyntaxError(f"expected '+' or '-' between acquisition terms at {s[pos:]!r}")

        first = False
        if pos >= n:
            raise AcquisitionSyntaxError("incomplete acquisition term after '+' or '-'")

        # Now we might have a numeric coefficient followed by optional '*' then '('
        # Or directly '('
        if s[pos] == "(":
            coeff_val = 1.0
        else:
            coeff_start = pos
            # Read until '*' or '(' or whitespace before '('
            while pos < n and s[pos] not in "*(" and not s[pos].isspace():
                pos += 1
            coeff_token = s[coeff_start:pos].strip()
            if not _COEFF_RE.fullmatch(coeff_token):
                raise AcquisitionSyntaxError(f"invalid coefficient {coeff_token!r} in acquisition term")
            try:
                coeff_val = float(coeff_token)
                if not math.isfinite(coeff_val):
                    raise ValueError
            except ValueError:
                raise AcquisitionSyntaxError(f"coefficient {coeff_token!r} must be a finite real number")

            # Skip whitespace
            while pos < n and s[pos].isspace():
                pos += 1
            # Optional '*'
            if pos < n and s[pos] == "*":
                pos += 1
                while pos < n and s[pos].isspace():
                    pos += 1

            if pos >= n or s[pos] != "(":
                raise AcquisitionSyntaxError(f"expected '(' after coefficient at {s[pos:]!r}")

        # Now s[pos] is '('
        pos += 1  # consume '('
        patch_start = pos
        paren_depth = 1
        while pos < n and paren_depth > 0:
            if s[pos] == "(":
                paren_depth += 1
            elif s[pos] == ")":
                paren_depth -= 1
            pos += 1

        if paren_depth != 0:
            raise AcquisitionSyntaxError("unclosed '(' in acquisition term")

        patch_content = s[patch_start:pos - 1]
        terms.append((sign * coeff_val, patch_content))

        # Skip whitespace
        while pos < n and s[pos].isspace():
            pos += 1

    if not terms:
        raise AcquisitionSyntaxError("acquisition requires at least one term")

    return terms


def parse_acquisition(source: str) -> AcquisitionSpec:
    """Parse a public acquisition recipe string into an AcquisitionSpec."""
    source_str = str(source).strip()
    if not source_str:
        raise AcquisitionSyntaxError("acquisition string cannot be empty")

    if ":" in source_str:
        base_part, terms_part = source_str.split(":", 1)
        base = _parse_base_measurement(base_part)
        raw_terms = _tokenize_terms(terms_part)
        terms = tuple(
            WeightedMeasurementTerm(coeff, _parse_patch(patch_str))
            for coeff, patch_str in raw_terms
        )
    else:
        base = _parse_base_measurement(source_str)
        terms = (WeightedMeasurementTerm(1.0, MeasurementPatch()),)

    from ..acquisition import resolve_acquisition
    field_arguments = (base.reference,) if base.reference is not None else ()
    acquisition = resolve_acquisition(base.kind, field_count=len(field_arguments))
    expected = acquisition.n_fields
    if len(field_arguments) != expected:
        raise AcquisitionSyntaxError(
            f"{base.kind} requires {expected} field argument(s); "
            f"received {len(field_arguments)}")

    return AcquisitionSpec(base=base, terms=terms, source=source_str)


__all__ = (
    "parse_acquisition",
    "parse_channel_expression",
)
