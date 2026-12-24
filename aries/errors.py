"""Shared user-facing error base, independent of numerical subsystems."""


class SpectroscopyError(ValueError):
    """Base class for errors which should be shown directly to CLI users."""

    def __init__(self,message,*,classification=None,stage=None):
        super().__init__(message)
        self.classification=classification
        if stage is not None:self.preparation_stage=stage


class ResponseExecutionError(RuntimeError):
    """A bound response program cannot be lowered without changing semantics."""
