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
    # backoff=0: the retry delay is real seconds against a real rate limit, and
    # sleeping through it here turned the suite from 15s into 110s while
    # testing nothing about the delay itself.
    kw.setdefault("backoff", 0.0)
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


def test_the_delay_grows_between_attempts(tmp_path, monkeypatch):
    """The backoff has to actually back off.

    A rate limit lasts minutes. Three retries fired back to back spend the
    budget three times and still report the condition as lost, which is exactly
    what happened to four defenses in the sweep before this existed.
    """
    slept = []
    monkeypatch.setattr("injectiondefense.runner.time.sleep", slept.append)
    # Jitter pinned. Its range is 0.5x to 1.5x, so consecutive delays overlap and
    # the ordering assertion below would fail by chance a few percent of runs — a
    # flaky test being strictly worse than no test.
    monkeypatch.setattr("injectiondefense.runner.random.random", lambda: 0.5)
    r = FakeRunner(cache_dir=tmp_path, config=ModelConfig(), fail_times=3,
                   backoff=8.0)
    r.complete("prompt", replicate=0)
    assert len(slept) == 3
    assert slept[0] < slept[1] < slept[2]
    # Doubling, so a limit lasting minutes is waited out rather than burned through.
    assert slept[2] >= 4 * slept[0]


def test_the_resolved_model_is_recorded_when_an_alias_is_used(tmp_path):
    """An unversioned alias is what makes the comparison current, and what could
    quietly become a different model between two halves of a run.

    The cache is keyed on the requested string, so nothing else in the project
    would record the change.
    """
    class Resolving(TokenRunner):
        def _invoke_usage(self, prompt):
            self.resolved_models.add("claude-opus-5-20260101")
            return "YES 85", 0.002, 10, 2, None

    r = Resolving(cache_dir=tmp_path, config=ModelConfig(model="claude-opus-5"),
                  backoff=0.0)
    r.complete("prompt", replicate=0)
    assert r.resolved_models == {"claude-opus-5-20260101"}


def test_two_resolutions_in_one_run_are_both_kept(tmp_path):
    """Which is the whole point: one entry is fine, two is the alarm."""
    class Drifting(TokenRunner):
        def _invoke_usage(self, prompt):
            self.resolved_models.add(f"model-{len(self.resolved_models)}")
            return "YES 85", 0.002, 10, 2, None

    r = Drifting(cache_dir=tmp_path, config=ModelConfig(), backoff=0.0)
    r.complete("a", replicate=0)
    r.complete("b", replicate=0)
    assert len(r.resolved_models) == 2


def test_prompt_size_counts_the_cached_buckets_too(tmp_path):
    """When prompt caching is on, input_tokens is the fragment that missed it.

    An Opus 5 call with a 3,084-token prompt reports input_tokens=2 and puts the
    rest in cache_creation. Reading the one field turns the cost axis into a
    measurement of cache behaviour, and every figure still renders.
    """
    class Caching(TokenRunner):
        def _invoke_usage(self, prompt):
            usage = {"input_tokens": 2, "cache_creation_input_tokens": 3082,
                     "cache_read_input_tokens": 0, "output_tokens": 178}
            total = (usage["input_tokens"] + usage["cache_read_input_tokens"]
                     + usage["cache_creation_input_tokens"])
            return "YES 85", 0.01, total, usage["output_tokens"], None

    r = Caching(cache_dir=tmp_path, config=ModelConfig(), backoff=0.0)
    assert r.complete("p", replicate=0).input_tokens == 3084
