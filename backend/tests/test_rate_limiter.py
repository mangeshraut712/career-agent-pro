"""Sliding-window behaviour of middleware.RateLimiter with a controlled clock."""
from datetime import datetime, timedelta

import pytest

import middleware
from middleware import RateLimiter, _configured_rate_limit


class Clock:
    def __init__(self):
        self.now_value = datetime(2026, 1, 1, 12, 0, 0)

    def now(self):
        return self.now_value

    def advance(self, **delta):
        self.now_value += timedelta(**delta)


@pytest.fixture
def clock(monkeypatch):
    fake = Clock()
    monkeypatch.setattr(middleware, "datetime", fake)
    return fake


def test_allows_up_to_the_limit_per_client(clock):
    limiter = RateLimiter(requests_per_minute=3)
    assert [limiter.is_allowed("a") for _ in range(4)] == [True, True, True, False]
    # Another client has its own budget.
    assert limiter.is_allowed("b") is True


def test_rejected_requests_do_not_use_up_the_window(clock):
    limiter = RateLimiter(requests_per_minute=2)
    limiter.is_allowed("a")
    limiter.is_allowed("a")
    for _ in range(5):
        assert limiter.is_allowed("a") is False
    assert len(limiter.requests["a"]) == 2


def test_window_slides_after_one_minute(clock):
    limiter = RateLimiter(requests_per_minute=2)
    limiter.is_allowed("a")
    clock.advance(seconds=30)
    limiter.is_allowed("a")
    assert limiter.is_allowed("a") is False

    clock.advance(seconds=31)  # the first request is now older than a minute
    assert limiter.is_allowed("a") is True
    assert limiter.is_allowed("a") is False


def test_periodic_cleanup_forgets_idle_clients_only(clock):
    limiter = RateLimiter(requests_per_minute=5)
    limiter.is_allowed("idle")
    clock.advance(minutes=4)
    limiter.is_allowed("busy")
    clock.advance(minutes=1, seconds=1)  # past the 5-minute cleanup interval

    limiter.is_allowed("new")

    assert "idle" not in limiter.requests
    assert "busy" in limiter.requests
    assert limiter.last_cleanup == clock.now()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 60), ("120", 120), ("0", 1), ("-5", 1), ("lots", 60), ("", 60)],
)
def test_configured_rate_limit_parses_and_clamps(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("RATE_LIMIT_PER_MINUTE", raising=False)
    else:
        monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", raw)
    assert _configured_rate_limit() == expected
