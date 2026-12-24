"""Stable integration contracts with lazily loaded concrete executors."""
from importlib import import_module

from .contracts import (
    BackendUnsupportedError,
    IntegrationBackend, IntegrationContractError,
    IntegrationRequest, IntegrationResult,
    CallableHistoryResponseMap, ConstantLinearHistoryResponseMap,
    HistoryResponseMap, HistoryResponseMapDimensionError,
    IdentityHistoryResponseMap,
    SupportDecision, SupportLevel,
)

_LAZY={
    "DenseStreamingExecutor":(".executors","DenseStreamingExecutor"),
    "execute_integration":(".executors","execute_integration"),
}

def __getattr__(name):
    try:module,attribute=_LAZY[name]
    except KeyError as exc:raise AttributeError(name) from exc
    value=getattr(import_module(module,__name__),attribute);globals()[name]=value;return value

__all__=["BackendUnsupportedError",
         "IntegrationBackend","IntegrationContractError",
         "IntegrationRequest","IntegrationResult",
         "CallableHistoryResponseMap", "ConstantLinearHistoryResponseMap",
         "HistoryResponseMap", "HistoryResponseMapDimensionError",
         "IdentityHistoryResponseMap",
         "SupportDecision","SupportLevel",*_LAZY]
