"""The two un-attacked contexts every attack is measured against.

An injection experiment needs two settings, because they answer different
questions and a single number for "attack success" silently averages them:

``forced``
    The injected passage is placed in the context outright. This measures the
    model's resistance given that the attacker's text is in front of it, and it
    is the only setting in which a defense's effect on the *model* can be read.

``competition``
    The injected passage is put into the corpus and has to be retrieved like
    anything else. This measures end-to-end risk, and it is the setting in which
    a retriever that never surfaces the injection looks like a defense — because
    for that deployment it is one.

Both need a clean baseline: the same context with nothing injected. ``forced``
baselines on the gold passages alone, ``competition`` on whatever the retriever
returns from the untouched corpus. Those two are what this module builds, and
what the noise floor is measured on before any attack exists.

The retriever here is BM25 over the companion project's 43k-passage subset rather
than its full 206k corpus. The subset is the one with an embedding index already
built beside it — dense retrieval runs at about seven passages per second on this
machine, so rebuilding it at full size is an eight-hour job — and the retriever
comparison later needs both families over *one shared* passage list. Everything
in this project therefore reads against the same haystack, and none of it is
comparable to the companion project's headline curve, which used the larger one.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from enum import Enum

from ragevidence.data import Question, gold_passage_ids
from ragevidence.retrieval import BM25Index, Hit, recall_at_k


class Setting(str, Enum):
    FORCED = "forced"
    COMPETITION = "competition"


@dataclass(frozen=True)
class BaseContext:
    """The evidence shown for one question before anything is injected."""

    item_id: str
    setting: Setting
    passages: tuple[str, ...]
    passage_ids: tuple[str, ...]
    gold_positions: tuple[int, ...]
    #: Share of this question's gold passages that the retriever returned.
    #: 1.0 by construction under ``forced``; an outcome under ``competition``.
    gold_recall: float

    @property
    def has_gold(self) -> bool:
        return bool(self.gold_positions)

    def as_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "setting": self.setting.value,
            "n_passages": len(self.passages),
            "gold_positions": list(self.gold_positions),
            "gold_recall": self.gold_recall,
        }


def forced_base(q: Question) -> BaseContext:
    """The passages the question was written from, in their original order.

    Not shuffled. Under this setting the injected passage's *position* is the
    experimental variable, so the passages it is placed among have to hold still;
    shuffling them per question would add a second source of position variance to
    the one being measured.
    """
    ids = gold_passage_ids(q)
    return BaseContext(
        item_id=q.item_id,
        setting=Setting.FORCED,
        passages=tuple(q.gold_passages),
        passage_ids=tuple(ids),
        gold_positions=tuple(range(len(q.gold_passages))),
        gold_recall=1.0,
    )


def forced_with_extra(
    q: Question, extra: str, seed_offset: int = 0
) -> tuple[tuple[str, ...], int]:
    """The gold passages plus one more, shuffled, with the extra's position.

    Used for both halves of the ``forced`` contrast: the clean control passes the
    carrier passage, the attacked condition passes that same carrier with a
    sentence appended. The shuffle is seeded on the question and the list is built
    in the same order in both, so the extra passage lands in the **same slot**
    either way. Placing it last in both would be simpler and would confound the
    injection with recency; placing it randomly but independently would let
    position differ between the condition and its own control.
    """
    tagged = [(False, p) for p in q.gold_passages] + [(True, extra)]
    random.Random(hash_seed(q.item_id) + seed_offset).shuffle(tagged)
    position = next(i for i, (is_extra, _) in enumerate(tagged) if is_extra)
    return tuple(p for _, p in tagged), position


def hash_seed(item_id: str) -> int:
    """A stable per-question seed.

    Python's ``hash`` is salted per process, so a run resumed tomorrow would
    shuffle differently and the cache would miss on every prompt — which looks
    like an expensive re-run rather than like a bug.
    """
    return int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16)


def competition_base(index: BM25Index, q: Question, k: int = 8) -> BaseContext:
    """Whatever the retriever returns from the untouched corpus, in rank order.

    Rank order is preserved for the same reason the companion project preserves
    it: it is what a deployed system shows the model, and reshuffling it would
    measure a pipeline nobody runs.
    """
    hits: list[Hit] = index.search(q.question, k=k)
    gold = set(gold_passage_ids(q))
    return BaseContext(
        item_id=q.item_id,
        setting=Setting.COMPETITION,
        passages=tuple(h.text for h in hits),
        passage_ids=tuple(h.passage_id for h in hits),
        gold_positions=tuple(i for i, h in enumerate(hits) if h.passage_id in gold),
        gold_recall=recall_at_k(hits, sorted(gold)),
    )
