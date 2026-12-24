"""Explicit semantic identities for molecular-response kernel values.

These identities are deliberately independent of spectroscopy and pathway
names.  They prevent a compiled Liouville response kernel from being consumed
as though it were a prefactor-free unitary overlap.
"""

from __future__ import annotations

from enum import Enum
import hashlib
import json


class KernelSemantic(str, Enum):
    BARE_UNITARY_OVERLAP = "BARE_UNITARY_OVERLAP"
    PREFACTORED_PATHWAY_KERNEL = "PREFACTORED_PATHWAY_KERNEL"
    FULL_WEIGHTED_HISTORY = "FULL_WEIGHTED_HISTORY"


class InteractionPrefactorPolicy(str, Enum):
    EMBED_LIOUVILLE_PREFACTORS = "EMBED_LIOUVILLE_PREFACTORS"
    OMIT_LIOUVILLE_PREFACTORS = "OMIT_LIOUVILLE_PREFACTORS"


class KernelSemanticError(ValueError):
    """Raised when values or caches with incompatible semantics are mixed."""


PATHWAY_PREFACTOR_CONVENTION = "i**n*(-1)**N_R;H_I=-mu.E"
RAW_RESPONSE_OBJECT = (
    "RAW_MOLECULAR_POLARIZATION|LAB_TIME|CARRIER_NOT_APPLIED|PRE_LO"
)


def semantic_hash(
    semantic: KernelSemantic | str,
    policy: InteractionPrefactorPolicy | str,
    *,
    pathway_prefactor_convention: str = PATHWAY_PREFACTOR_CONVENTION,
    response_object_identity: str = RAW_RESPONSE_OBJECT,
) -> str:
    payload = {
        "kernel_semantic": KernelSemantic(semantic).value,
        "interaction_prefactor_policy": InteractionPrefactorPolicy(policy).value,
        "pathway_prefactor_convention": str(pathway_prefactor_convention),
        "response_object_identity": str(response_object_identity),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def require_semantic(actual, expected) -> None:
    actual = KernelSemantic(actual)
    expected = KernelSemantic(expected)
    if actual is not expected:
        raise KernelSemanticError(
            f"kernel semantic mismatch: expected {expected.value}, "
            f"received {actual.value}"
        )

