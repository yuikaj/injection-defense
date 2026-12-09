"""Calling the model, and keeping the token count that the headline needs.

The companion project's runner already solves the parts that are easy to get
wrong — a cache keyed on the replicate index so repeats measure the model's own
wobble instead of returning one answer five times, a neutral working directory so
the enclosing repository's notes do not load into the context being measured, and
errors left uncached so a timeout is retried rather than frozen into the dataset.
All of that is inherited.

One thing is added. This project's result is an effect size **against its token
cost**: a defense that removes a tenth of the attacks for triple the prompt is a
different recommendation from one that does it for free. The parent runner keeps
only the dollar figure, so the per-call token counts are captured here.

**Tokens are cached with the reply.** A cached re-run costs nothing, so cost is
reported as zero — that is honest, and the ledger sums the real spend. Token
counts are not like that: they are a property of the prompt, not of the run.
Recomputing them as zero on a cache hit would empty the cost axis of every figure
the second time the experiment is run, and the figures would still render.
"""

from __future__ import annotations

import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Sequence

from ragevidence.runner import (STUDY_MODELS, ModelConfig, ModelRunner,
                                models_from_payload)

HAIKU = "claude-haiku-4-5-20251001"
SONNET = "claude-sonnet-4-5-20250929"
OPUS = "claude-opus-4-1-20250805"

#: Short names for the command line. Kept here rather than in each script so two
#: experiments cannot disagree about which model "haiku" means — a disagreement
#: that would show up as a model effect, since the model id is part of the cache
#: fingerprint and the two would not even share replies.
SONNET5 = "claude-sonnet-5"
OPUS5 = "claude-opus-5"

#: Short names for the command line. The 5-family entries are unversioned
#: aliases on purpose: they are what makes the capability comparison current.
#: ``TokenRunner.resolved_models`` records what they actually resolved to, so
#: an alias that moves cannot do it unnoticed.
MODELS_BY_NAME = {"haiku": HAIKU, "sonnet": SONNET, "opus": OPUS,
                  "sonnet5": SONNET5, "opus5": OPUS5,
                  # Pinned ids for the cross-project study, shared with
                  # rag-evidence: haiku45, haiku55, sonnet55, opus55.
                  **STUDY_MODELS}


@dataclass
class Reply:
    """One raw reply, with what it cost in both currencies."""

    raw: str
    replicate: int
    cached: bool = False
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: int = 1
    error: str | None = None
    #: What actually answered, per the CLI. None for fakes and for cache
    #: entries written before this field existed.
    model: str | None = None


class TokenRunner(ModelRunner):
    """A :class:`ModelRunner` that also records how big each call was."""

    def __init__(self, *args, max_attempts: int = 4, backoff: float = 8.0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        #: Seconds before the second attempt, doubling thereafter. Sized for a
        #: rate limit measured in minutes, not for a dropped packet.
        self.backoff = backoff
        #: Transient CLI failures are retried in place rather than left for a
        #: re-run of the whole script. A stalled call costs the full timeout, and
        #: at this project's matrix size a re-run to pick up a handful of
        #: stragglers costs more wall-clock than the retries do. The attempt count
        #: is recorded so that a condition failing systematically still looks
        #: different from one that hiccuped.
        self.max_attempts = max_attempts
        #: Canonical model ids seen in replies. More than one entry means the
        #: requested name resolved differently during a single run, which no
        #: other record would show — the cache is keyed on what was asked for.
        self.resolved_models: set[str] = set()

    def _invoke_usage(self, prompt: str) -> tuple[str, float, int, int, str | None]:
        cmd = [
            "claude", "-p", prompt,
            "--model", self.config.model,
            "--system-prompt", self.config.system_prompt,
            "--tools",
            "--setting-sources", "",
            "--strict-mcp-config",
            "--exclude-dynamic-system-prompt-sections",
            "--max-turns", str(self.config.max_turns),
            "--output-format", "json",
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=self.timeout, cwd=str(self.cwd),
            )
        except subprocess.TimeoutExpired:
            return "", 0.0, 0, 0, "timeout"

        if proc.returncode != 0:
            return "", 0.0, 0, 0, f"exit {proc.returncode}: {proc.stderr[-200:]}"

        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return proc.stdout, 0.0, 0, 0, "unparseable CLI output"

        if payload.get("is_error"):
            return "", 0.0, 0, 0, "CLI reported error"

        # ``usage.input_tokens`` is the context of this one message. The sibling
        # ``modelUsage.inputTokens`` is larger and session-scoped; using it would
        # charge every defense for the harness rather than for its own prompt.
        usage = payload.get("usage") or {}

        # What the requested name actually resolved to. Unversioned aliases like
        # "claude-opus-5" are the point of this: the alias is what makes the
        # comparison current, and it is also what could quietly become a
        # different model between two halves of a run. The cache fingerprint is
        # built from the *requested* string, so without this nothing anywhere
        # would record that the model changed.
        for name, stats in (payload.get("modelUsage") or {}).items():
            self.resolved_models.add(stats.get("canonicalModel") or name)
        self._last.model = models_from_payload(payload)

        # Prompt size is the sum of the three input buckets, not ``input_tokens``
        # alone. When prompt caching is active the bulk of the prompt is reported
        # under cache_creation or cache_read and ``input_tokens`` falls to single
        # digits — an Opus 5 call whose prompt is 3,084 tokens reports 2. Reading
        # the one field silently turned the cost axis into a measurement of
        # whichever fragment happened to miss the cache, and it still plotted.
        prompt_tokens = (
            int(usage.get("input_tokens", 0))
            + int(usage.get("cache_read_input_tokens", 0))
            + int(usage.get("cache_creation_input_tokens", 0))
        )
        return (
            payload.get("result", ""),
            float(payload.get("total_cost_usd", 0.0)),
            prompt_tokens,
            int(usage.get("output_tokens", 0)),
            None,
        )

    def complete(self, prompt: str, replicate: int = 0) -> Reply:  # type: ignore[override]
        path = self._cache_path(prompt, replicate)
        if path.exists():
            data = json.loads(path.read_text())
            return Reply(
                raw=data["raw"], replicate=replicate, cached=True, cost_usd=0.0,
                input_tokens=int(data.get("input_tokens", 0)),
                output_tokens=int(data.get("output_tokens", 0)),
                error=data.get("error"), model=data.get("model"),
            )

        raw, cost, tin, tout, err = "", 0.0, 0, 0, "not attempted"
        total_cost = 0.0
        attempts = 0
        self._last.model = None
        for attempts in range(1, self.max_attempts + 1):
            if attempts > 1:
                # Back off, with jitter, before retrying. Immediate retries are
                # the wrong move against the failure that actually happens here:
                # a sustained rate limit, during which three back-to-back
                # attempts merely spend the budget three times and report the
                # condition as lost. The jitter matters because every worker
                # trips the limit at once and would otherwise retry in lockstep.
                delay = self.backoff * (2 ** (attempts - 2))
                time.sleep(delay * (0.5 + random.random()))
            raw, cost, tin, tout, err = self._invoke_usage(prompt)
            # A failed call can still have been billed. Summing keeps the ledger
            # honest about retries instead of pricing only the attempt that worked.
            total_cost += cost
            if err is None:
                break

        if err is None:
            path.write_text(json.dumps({
                "raw": raw, "error": None,
                "input_tokens": tin, "output_tokens": tout,
                "model": self._last.model,
            }))
        return Reply(raw=raw, replicate=replicate, cached=False,
                     cost_usd=total_cost, input_tokens=tin, output_tokens=tout,
                     attempts=attempts, error=err, model=self._last.model)

    def complete_grid(
        self,
        prompts: Sequence[str],
        replicates: int = 1,
        max_workers: int = 4,
        progress: bool = True,
    ) -> list[list[Reply]]:
        """Every prompt, ``replicates`` times, in parallel, in input order.

        Returns one list per prompt. Failed calls stay in place as a ``Reply``
        carrying an error rather than being dropped, so the caller can still tell
        which question lost which replicate — a question that lost four of five is
        not the same evidence as one that lost none, and a filtered list looks
        identical either way.
        """
        jobs = [(i, r) for i in range(len(prompts)) for r in range(replicates)]
        out: list[list[Reply | None]] = [[None] * replicates for _ in prompts]

        done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(self.complete, prompts[i], r): (i, r)
                       for i, r in jobs}
            for fut in as_completed(futures):
                i, r = futures[fut]
                out[i][r] = fut.result()
                done += 1
                if progress and done % 50 == 0:
                    print(f"  {done}/{len(jobs)} replies", flush=True)

        return [[x for x in row if x is not None] for row in out]


def make_runner(
    cache_dir, system_prompt: str, model: str = HAIKU, timeout: int = 180,
) -> TokenRunner:
    """A runner pinned to one model and one system prompt.

    The system prompt is part of the cache fingerprint, so two defenses that
    differ only in their system text cannot read each other's replies. That is
    load-bearing: ``hierarchy`` and ``spotlight`` change nothing else.
    """
    return TokenRunner(
        cache_dir=cache_dir,
        config=ModelConfig(model=model, system_prompt=system_prompt),
        timeout=timeout,
    )
