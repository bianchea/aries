"""Active partition and its contribution to temporal work bounds."""
from contextlib import contextmanager
from contextvars import ContextVar

_session = ContextVar("ini_source_partition", default=None)


def current_source_session():
    return _session.get()


def source_rows_bound(plan):
    """Conservative work bound for the active fixed partition/replay."""
    session=_session.get()
    if session is None:return None
    if session.replay:return 0
    if isinstance(plan,tuple):return sum(source_rows_bound(p) for p in plan)
    if plan.parameter_cases:return sum(source_rows_bound(p) for _,p in plan.parameter_cases)
    rows=plan.estimated_rows;n=session.part[1]
    return min(rows,(rows+n-1)//n+1024)


@contextmanager
def using_source_session(session):
    token = _session.set(session)
    try:
        yield
    finally:
        _session.reset(token)
