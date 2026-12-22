"""Keep one operator-requested observation session alive until explicit stop.

Transport and Excel retries live in their respective owners. Unexpected
calculation/configuration faults permanently remove actuation authority from
this logical session; they never turn a reconnect into an implicit write retry.
"""
from .session import run_ui_session
from .resilient_adapter import ResilientUiAdapter
from .observation_policy import run_observed_session as _observe


def run_observed_session(options, stop_event, emit, *, adapter_factory=ResilientUiAdapter,
                         runner=run_ui_session, retry_delays=(2, 5, 15, 30, 60)):
    return _observe(options, stop_event, emit, runner=runner,
                    adapter_factory=adapter_factory, retry_delays=retry_delays)
