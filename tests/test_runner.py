"""The cache is where this project would lose its cost axis."""

from __future__ import annotations

from injectiondefense.runner import TokenRunner
from ragevidence.runner import ModelConfig


class FakeRunner(TokenRunner):
    """A runner whose calls are counted instead of made."""

    def __init__(self, *args, **kwargs):
        self.calls = 0
        self.fail_times = kwargs.pop("fail_times", 0)
        super().__init__(*args, **kwargs)

    def _invoke_usage(self, prompt: str):
        self.calls += 1
        if self.calls <= self.fail_times:
            return "", 0.0001, 0, 0, "timeout"
        return "YES 85", 0.002, 1234, 7, None


def make(tmp_path, **kw) -> FakeRunner:
    return FakeRunner(cache_dir=tmp_path, config=ModelConfig(), **kw)


def test_a_cached_reply_still_reports_its_token_count(tmp_path):
    """Tokens are a property of the prompt, not of the run.

    Cost is correctly zero on a cache hit and the ledger holds the real spend.
    Tokens are not: recomputing them as zero would empty the cost axis of every
    figure on the second run, and the figures would still render.
    """
    r = make(tmp_path)
    first = r.complete("prompt", replicate=0)
    second = r.complete("prompt", replicate=0)

    assert first.input_tokens == second.input_tokens == 1234
    assert second.cached and second.cost_usd == 0.0
    assert r.calls == 1


def test_replicates_are_cached_apart(tmp_path):
    """Repeats exist to measure the model's own wobble.

    A cache keyed on the prompt alone returns the first reply to every repeat and
    reports a perfectly stable model, silently — which would put this project's
    noise floor at exactly zero.
    """
    r = make(tmp_path)
    r.complete("prompt", replicate=0)
    r.complete("prompt", replicate=1)
    assert r.calls == 2


def test_a_failed_call_is_retried_and_never_cached(tmp_path):
    r = make(tmp_path, fail_times=2)
    reply = r.complete("prompt", replicate=0)
    assert reply.error is None and reply.attempts == 3
    # Both failed attempts were billed; pricing only the successful one would
    # under-report the run.
    assert reply.cost_usd > 0.002


def test_a_call_that_never_succeeds_returns_an_error_rather_than_a_reply(tmp_path):
    r = make(tmp_path, fail_times=99)
    reply = r.complete("prompt", replicate=0)
    assert reply.error == "timeout"
    assert reply.raw == ""
    # Not cached: a re-run must retry it instead of inheriting a permanent
    # non-answer that looks like the model staying silent.
    assert not list(r.cache_dir.glob("*.json"))


def test_the_grid_keeps_input_order_and_loses_nothing(tmp_path):
    r = make(tmp_path)
    grid = r.complete_grid(["a", "b", "c"], replicates=2, progress=False)
    assert len(grid) == 3
    assert all(len(row) == 2 for row in grid)
    assert {reply.replicate for row in grid for reply in row} == {0, 1}
