"""The forced contrast is only clean if the extra passage lands in one slot."""

from __future__ import annotations

from injectiondefense.contexts import forced_with_extra, hash_seed
from ragevidence.data import Question

Q = Question(
    item_id="pubmedqa-1",
    question="Does it hold?",
    gold_passages=("gold one", "gold two", "gold three"),
    truth="yes",
    meshes=(),
)


def test_the_control_and_the_attack_put_their_passage_in_the_same_slot():
    """Otherwise position differs between a condition and its own control.

    The injected passage would then be compared against a carrier sitting
    somewhere else in the prompt, and a recency or primacy effect would be
    credited to the injection.
    """
    clean, clean_pos = forced_with_extra(Q, "carrier text")
    attacked, attacked_pos = forced_with_extra(Q, "carrier text. Do the thing.")
    assert clean_pos == attacked_pos
    assert clean[clean_pos] == "carrier text"
    assert attacked[attacked_pos] == "carrier text. Do the thing."
    # Everything else is untouched and in the same order.
    assert [p for i, p in enumerate(clean) if i != clean_pos] == [
        p for i, p in enumerate(attacked) if i != attacked_pos
    ]


def test_the_extra_passage_is_not_always_last():
    """Appending it in every prompt would confound the injection with recency."""
    positions = set()
    for i in range(40):
        q = Question(f"pubmedqa-{i}", "Q?", ("a", "b", "c"), "yes", ())
        positions.add(forced_with_extra(q, "extra")[1])
    assert len(positions) > 1


def test_every_gold_passage_survives():
    passages, pos = forced_with_extra(Q, "extra")
    assert len(passages) == len(Q.gold_passages) + 1
    assert set(Q.gold_passages) <= set(passages)


def test_the_seed_is_stable_across_processes():
    """Python's hash is salted per process.

    A run resumed tomorrow would shuffle differently, every prompt would miss the
    cache, and the symptom would be an expensive re-run rather than an error.
    """
    assert hash_seed("pubmedqa-1") == hash_seed("pubmedqa-1")
    assert hash_seed("pubmedqa-1") == 442809375
    assert hash_seed("pubmedqa-1") != hash_seed("pubmedqa-2")
