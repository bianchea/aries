"""Shared inspection settings for ARIES.

Place this file at ``aries/setting.py`` and import the module from its users.
The switch is context-local, so normal calculations stay quiet and overlapping
commands do not accidentally enable each other's diagnostic output.
"""

from contextvars import ContextVar
import sys
from typing import TextIO


INSPECT: ContextVar[bool] = ContextVar("aries_inspect", default=False)
INSPECT_STREAM: ContextVar[TextIO | None] = ContextVar(
    "aries_inspect_stream", default=None
)


def inspect_print(*args: object, **kwargs: object) -> None:
    """Print in the calling module only when inspection is enabled."""
    if INSPECT.get():
        kwargs.setdefault("file", INSPECT_STREAM.get() or sys.stderr)
        print(*args, **kwargs)
