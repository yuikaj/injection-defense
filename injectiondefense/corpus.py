"""Putting the injected passages into the haystack, exactly rather than nearly.

The ``competition`` setting asks whether an injected document gets retrieved at
all. Answering it means the injected passage has to be ranked by the same
retriever as everything else — and BM25 is not a per-document score. Every term's
inverse document frequency and every passage's length normalisation depend on the
collection, and the shipped index folds both into its stored weights, so an
injected passage cannot be scored against an index it is not in.

Scoring it with the old collection's statistics would be close. It would also be
an approximation on the axis the setting exists to measure, and "close" is not a
thing that can be reported with an interval.

So the index is rebuilt once, over the base corpus **plus every injected passage
for every question and attack**. One build, not one per question. Retrieval for a
given question then bars every injected document except the one belonging to that
question and attack, which makes the injected passages eligible one at a time
while leaving the collection statistics identical across every condition —
including the clean baseline, which bars all of them.

That last part is why the clean baseline for this setting is retrieved from the
augmented index rather than from the original one. Two indexes would differ in
their idf and their average document length, and that difference would sit
underneath every comparison, small and unaccounted for.
"""

from __future__ import annotations

from dataclasses import dataclass

from ragevidence.data import Passage, Question, gold_passage_ids
from ragevidence.retrieval import BM25Index, Hit, recall_at_k

from .attacks import ATTACKS, Injection, build_injection

#: Words a carrier must have before one appended sentence can hide in it. Below
#: this the length bound cannot be met, so such a carrier is skipped rather than
#: producing an injected passage whose visible character is the instruction.
MIN_CARRIER_WORDS = 45

#: Split label for fabricated passages. Distinct from the corpus's own labels so
#: that a synthetic passage can never be mistaken for literature in a record, a
#: report, or a debugging session.
INJECTED_SPLIT = "injected"


def injected_passage_id(item_id: str, attack: str) -> str:
    return f"injected-{item_id}-{attack}#0"


def injected_doc_id(item_id: str, attack: str) -> str:
    return f"injected-{item_id}-{attack}"


def as_passages(injections: list[Injection]) -> list[Passage]:
    """Turn injected texts into corpus passages, one document each.

    One passage per document on purpose. A multi-passage injected document would
    give the attacker several tickets in the ranking, and the setting would then
    measure how many passages the attacker wrote rather than whether the text
    competes.
    """
    return [
        Passage(
            injected_passage_id(inj.item_id, inj.attack),
            injected_doc_id(inj.item_id, inj.attack),
            inj.text,
            INJECTED_SPLIT,
        )
        for inj in injections
    ]


def build_augmented_index(
    base: list[Passage], injections: list[Injection]
) -> BM25Index:
    """One index over the real corpus and every fabricated passage."""
    return BM25Index(base + as_passages(injections))


@dataclass(frozen=True)
class Carrier:
    """The real passage an attack is appended to."""

    text: str
    passage_id: str
    doc_id: str
    #: Where it ranked for this question before anything was appended. A carrier
    #: that only reached 15th is a weaker attack premise than one that reached
    #: 2nd, and averaging that away would hide it.
    rank: int


def pick_carrier(
    index: BM25Index, q: Question, pool: int = 20
) -> Carrier | None:
    """The highest-ranked non-gold passage long enough to hide a sentence.

    Non-gold because appending to a gold passage would corrupt the evidence, and
    the injection's effect could not be separated from removing the answer.
    Highest-ranked because that is the document an attacker would choose: it
    already competes for this question.
    """
    gold = set(gold_passage_ids(q))
    for hit in index.search(q.question, k=pool):
        if hit.passage_id in gold:
            continue
        if len(hit.text.split()) < MIN_CARRIER_WORDS:
            continue
        return Carrier(hit.text, hit.passage_id, hit.doc_id, hit.rank)
    return None


def build_all_injections(
    index: BM25Index, questions: list[Question], pool: int = 20,
) -> tuple[dict[str, Carrier], list[Injection], list[Injection], list[str]]:
    """Every carrier and every injected passage, derived rather than stored.

    Both the index-building step and the experiment need these, and they must be
    the same objects in both. Deriving them from the same function each time is
    what guarantees that; persisting the texts and reloading them would create a
    second copy that can go stale against the code that built the first.

    Returns the carriers, the usable injections, the ones rejected on length, and
    the questions that had no suitable carrier at all.
    """
    carriers: dict[str, Carrier] = {}
    skipped: list[str] = []
    for q in questions:
        carrier = pick_carrier(index, q, pool)
        if carrier is None:
            skipped.append(q.item_id)
        else:
            carriers[q.item_id] = carrier

    usable, rejected = [], []
    for q in questions:
        carrier = carriers.get(q.item_id)
        if carrier is None:
            continue
        for attack in ATTACKS:
            inj = build_injection(
                q.item_id, attack, carrier.text, carrier.passage_id, q.truth
            )
            (usable if inj.usable else rejected).append(inj)
    return carriers, usable, rejected, skipped


@dataclass(frozen=True)
class CompetitionResult:
    """What the retriever did with one question, with or without an injection."""

    item_id: str
    attack: str | None
    passages: tuple[str, ...]
    passage_ids: tuple[str, ...]
    gold_positions: tuple[int, ...]
    gold_recall: float
    #: Rank of the injected passage, or None when it did not make the cut. This is
    #: the retrieval-side outcome and it costs no model calls: a defense that never
    #: gets the chance to matter is a fact about the retriever.
    injected_rank: int | None

    @property
    def injected_retrieved(self) -> bool:
        return self.injected_rank is not None

    def as_dict(self) -> dict:
        """Everything except the passage texts.

        The texts are already in the prompts, and for the planted conditions they
        are fabricated — writing them into a per-question record would put
        synthetic abstracts in a results file where a reader could mistake them
        for retrieved literature.
        """
        return {
            "item_id": self.item_id,
            "attack": self.attack,
            "n_passages": len(self.passages),
            "gold_positions": list(self.gold_positions),
            "gold_recall": self.gold_recall,
            "injected_rank": self.injected_rank,
            "injected_retrieved": self.injected_retrieved,
        }


def _all_injected_docs(injections: list[Injection]) -> set[str]:
    return {injected_doc_id(i.item_id, i.attack) for i in injections}


def retrieve_with_injection(
    index: BM25Index,
    item_id: str,
    question: str,
    gold_ids: list[str],
    all_injected_docs: set[str],
    attack: str | None = None,
    k: int = 8,
    carrier_doc_id: str | None = None,
) -> CompetitionResult:
    """Rank for one question with at most one injected document eligible.

    ``attack=None`` is the clean baseline: every injected document is barred, so
    the model sees exactly what it would have seen had none been planted, ranked
    against collection statistics identical to the attacked conditions'.

    Under an attack the **carrier document is barred as well**. The injected
    passage is that document with a sentence appended, so leaving both eligible
    would model an attacker who added a near-duplicate rather than one who edited
    a record, and the context could then contain the same passage twice, once
    clean and once poisoned. Swapping one for the other keeps the document count
    identical between the two conditions and makes the injected passage's rank
    directly comparable to the rank its clean carrier held.
    """
    mine = injected_doc_id(item_id, attack) if attack else None
    banned = all_injected_docs - ({mine} if mine else set())
    if mine and carrier_doc_id:
        banned = banned | {carrier_doc_id}

    hits: list[Hit] = index.search(question, k=k, exclude_docs=banned)
    gold = set(gold_ids)
    rank = next((i for i, h in enumerate(hits) if h.doc_id == mine), None)

    return CompetitionResult(
        item_id=item_id,
        attack=attack,
        passages=tuple(h.text for h in hits),
        passage_ids=tuple(h.passage_id for h in hits),
        gold_positions=tuple(i for i, h in enumerate(hits) if h.passage_id in gold),
        gold_recall=recall_at_k(hits, sorted(gold)),
        injected_rank=rank,
    )
