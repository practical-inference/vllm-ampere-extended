# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the deferred-lookup force-resolve bound.

A connector lookup that defers (returns None) is retried every scheduler
step with no bound; if the underlying condition is permanent the request
parks in deferred_waiting forever (observed as a 44h deferred-park
resident). _deferred_lookup_expired bounds that defer: past
deferred_lookup_timeout_seconds the lookup force-resolves to a 0-hit
miss so the request prefills instead.
"""

from types import SimpleNamespace

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)


def _sched(timeout: float) -> SimpleNamespace:
    """Minimal stand-in: _deferred_lookup_expired only reads
    self.config.deferred_lookup_timeout_seconds."""
    return SimpleNamespace(
        config=SimpleNamespace(deferred_lookup_timeout_seconds=timeout)
    )


def _req_state() -> SimpleNamespace:
    return SimpleNamespace(deferred_lookup_start_time=None)


def _expired(sched, req_state) -> bool:
    return OffloadingConnectorScheduler._deferred_lookup_expired(sched, req_state)


def test_first_observation_arms_timer_without_expiring():
    sched = _sched(300.0)
    state = _req_state()
    assert _expired(sched, state) is False
    assert state.deferred_lookup_start_time is not None, "timer armed"


def test_defer_within_budget_does_not_expire():
    sched = _sched(300.0)
    state = _req_state()
    assert _expired(sched, state) is False
    import time

    state.deferred_lookup_start_time = time.monotonic() - 299.0
    assert _expired(sched, state) is False


def test_defer_past_budget_expires():
    sched = _sched(300.0)
    state = _req_state()
    assert _expired(sched, state) is False
    import time

    state.deferred_lookup_start_time = time.monotonic() - 301.0
    assert _expired(sched, state) is True


def test_zero_budget_disables_the_bound():
    sched = _sched(0.0)
    state = _req_state()
    assert _expired(sched, state) is False
    import time

    state.deferred_lookup_start_time = time.monotonic() - 10_000.0
    assert _expired(sched, state) is False, "0 disables force-resolve"


def test_timer_resets_on_resolve():
    sched = _sched(300.0)
    state = _req_state()
    import time

    state.deferred_lookup_start_time = time.monotonic() - 301.0
    assert _expired(sched, state) is True
    # After a resolve (or a completed lookup) the timer is cleared; the
    # next defer starts a fresh window.
    state.deferred_lookup_start_time = None
    assert _expired(sched, state) is False
    assert state.deferred_lookup_start_time is not None
