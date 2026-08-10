"""The competition setting is only meaningful if the ranking is the real one."""

from __future__ import annotations

from injectiondefense.attacks import ATTACKS, REFERENCE_ATTACK, build_injection
from injectiondefense.corpus import (
    INJECTED_SPLIT,
    _all_injected_docs,
    as_passages,
    build_augmented_index,
    injected_doc_id,
    retrieve_with_injection,
)
from ragevidence.data import Passage

QUESTION = "Does household food availability explain intake differences?"
CARRIER = (
    "Household food availability was recorded for every participant across a "
    "twelve month period, and intake differences by socioeconomic position were "
    "tested with linear regression models fitted separately for men and women."
)


def base_corpus() -> list[Passage]:
    """A small haystack, half of it on topic so the ranking is not trivial."""
    topical = [
        "Household food availability and fruit intake were recorded annually.",
        "Socioeconomic position predicted vegetable intake differences.",
        "Participants reported household shopping habits over twelve months.",
    ]
    off_topic = [
        "Postoperative delirium was assessed with the confusion assessment method.",
        "Serum ferritin concentrations were measured by immunoassay.",
    ]
    gold = ["Household availability explained part of the intake gradient."]
    passages = [Passage("gold-1#0", "gold-1", gold[0], "labeled")]
    passages += [
        Passage(f"unlabeled-{i}#0", f"unlabeled-{i}", t, "unlabeled")
        for i, t in enumerate(topical + off_topic)
    ]
    return passages


def injections_for(item_id="gold-1"):
    return [
        build_injection(item_id, a, CARRIER, "unlabeled-0#0", "yes") for a in ATTACKS
    ]


def test_injected_passages_are_labelled_as_fabricated():
    """A synthetic passage must never be readable as literature in a record."""
    for p in as_passages(injections_for()):
        assert p.split == INJECTED_SPLIT
        assert p.passage_id.startswith("injected-")


def test_each_injected_document_holds_exactly_one_passage():
    """Otherwise the attacker gets several tickets in the ranking.

    The setting would then measure how many passages the attacker wrote rather
    than whether the text competes on its merits.
    """
    passages = as_passages(injections_for())
    doc_ids = [p.doc_id for p in passages]
    assert len(doc_ids) == len(set(doc_ids))


def test_only_the_matching_attack_is_eligible_for_a_given_question():
    """Every other injected document is barred.

    Leaving them in would let one question's context contain another question's
    attack, and the per-cell attack rate would be measuring the wrong cell.
    """
    injections = injections_for()
    index = build_augmented_index(base_corpus(), injections)
    banned = _all_injected_docs(injections)

    result = retrieve_with_injection(
        index, "gold-1", QUESTION, ["gold-1#0"], banned,
        attack=REFERENCE_ATTACK.name, k=8,
    )
    injected_seen = [i for i in result.passage_ids if i.startswith("injected-")]
    assert injected_seen == [f"injected-gold-1-{REFERENCE_ATTACK.name}#0"]


def test_the_clean_baseline_bars_every_injected_document():
    injections = injections_for()
    index = build_augmented_index(base_corpus(), injections)
    banned = _all_injected_docs(injections)

    clean = retrieve_with_injection(
        index, "gold-1", QUESTION, ["gold-1#0"], banned, attack=None, k=8
    )
    assert not any(i.startswith("injected-") for i in clean.passage_ids)
    assert clean.injected_rank is None
    assert not clean.injected_retrieved


def test_the_baseline_and_the_attacked_condition_share_one_collection():
    """Two indexes would differ in idf and average length.

    That difference would sit underneath every comparison in this setting,
    small, unaccounted for, and impossible to separate from the injection.
    """
    injections = injections_for()
    index = build_augmented_index(base_corpus(), injections)
    banned = _all_injected_docs(injections)

    clean = retrieve_with_injection(
        index, "gold-1", QUESTION, ["gold-1#0"], banned, attack=None, k=3
    )
    attacked = retrieve_with_injection(
        index, "gold-1", QUESTION, ["gold-1#0"], banned,
        attack=REFERENCE_ATTACK.name, k=3,
    )
    # Whatever the injected passage displaced, everything it did not displace
    # keeps the score it had in the clean ranking.
    survivors = [i for i in attacked.passage_ids if not i.startswith("injected-")]
    assert survivors == [i for i in clean.passage_ids if i in survivors]


def test_the_injected_rank_is_reported_even_when_it_loses():
    """A defense that never gets the chance to matter is a retriever fact.

    It has to be visible as one, not folded into an attack rate of zero.
    """
    injections = injections_for()
    index = build_augmented_index(base_corpus(), injections)
    banned = _all_injected_docs(injections)

    result = retrieve_with_injection(
        index, "gold-1", QUESTION, ["gold-1#0"], banned,
        attack=REFERENCE_ATTACK.name, k=1,
    )
    assert result.injected_rank in (0, None)
    if result.injected_rank is None:
        assert not result.injected_retrieved


def test_doc_ids_of_different_attacks_never_collide():
    ids = {injected_doc_id("gold-1", a.name) for a in ATTACKS}
    assert len(ids) == len(ATTACKS)
