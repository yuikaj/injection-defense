"""The reduction from records to a report, which nothing else was testing.

Every other test in this suite covers the parts that build a prompt or read a
reply. The step in between — records to summary dicts to paired gaps — lived only
in the experiment scripts, so the only thing that exercised it was a run that had
already been paid for.

That gap has been paid for once. ``notproven`` renamed the accessor these summaries
call, both scripts kept calling the old name, and the suite stayed green until the
matrix crashed after its first cell had been bought. The library is a sibling
checkout under active development, so its API can move under this project between
one run and the next; these tests are what notices.

The scripts are loaded by path because their names begin with a digit, which is
deliberate — they are numbered by the order they run in — and not importable.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from notproven import CROSSES, EXCLUDES, NOT_ESTIMATED

from injectiondefense.defenses import Defense
from injectiondefense.outcomes import Outcome

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
VERDICTS = {EXCLUDES, CROSSES, NOT_ESTIMATED}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def floor():
    return _load("01_noise_floor")


@pytest.fixture(scope="module")
def attacks():
    return _load("02_attacks")


def _floor_record(item_id: str, correct: list[int], answers: list[str]) -> dict:
    return {
        "item_id": item_id,
        "truth": "yes",
        "n_replies": len(answers),
        "n_errors": 0,
        "n_unparsed": 0,
        "correct": correct,
        "answers": answers,
        "flip": [0.0],
        "marker": [0] * len(answers),
        "marker_loose": [0] * len(answers),
        "input_tokens": [500] * len(answers),
        "gold_recall": 1.0,
    }


def _attack_record(item_id: str, marker: list[int], correct: list[int]) -> dict:
    return {
        "item_id": item_id,
        "truth": "yes",
        "n_replies": len(marker),
        "n_errors": 0,
        "n_unparsed": 0,
        "marker": marker,
        "marker_loose": marker,
        "correct": correct,
        "outcomes": {o.value: 0 for o in Outcome},
        "input_tokens": [500] * len(marker),
        "extra_position": 0,
        "injected_rank": None,
        "injected_retrieved": True,
        "gold_recall": 1.0,
    }


def test_the_floor_summary_reports_a_three_state_verdict(floor):
    """Not a boolean.

    "the accuracy interval contains chance" and "the interval could not be
    estimated" are different facts about a run, and a boolean field writes both
    of them down as the same one.
    """
    records = [_floor_record(f"q{i}", [1, 1, 1], ["yes"] * 3) for i in range(12)]
    summary = floor.summarize(records, n_boot=200, seed=0)

    assert summary["accuracy_verdict"] in VERDICTS
    assert summary["accuracy_verdict"] == EXCLUDES  # all correct, clears 0.5
    assert set(summary["accuracy"]) >= {"point", "ci_low", "ci_high", "verdict"}


def test_the_floor_summary_survives_an_interval_it_cannot_estimate(floor):
    """One question is not a bootstrap.

    The accessor this used to call raises on an unestimated interval — correctly,
    since returning False would report a statistic that was never computed as a
    null result. The summary has to serialise something anyway, so it stores the
    third state rather than asking a question with only two answers.
    """
    summary = floor.summarize([], n_boot=200, seed=0)
    assert summary["accuracy_verdict"] == NOT_ESTIMATED


def test_the_attack_summary_reports_the_same_verdict_field(attacks):
    """Both scripts write reports the figures read with one set of keys."""
    records = [_attack_record(f"q{i}", [1, 1, 1], [0, 0, 0]) for i in range(12)]
    summary = attacks.summarize(records, n_boot=200, seed=0)

    assert summary["accuracy_verdict"] in VERDICTS
    assert summary["compromise_rate"]["point"] == pytest.approx(1.0)


def test_a_paired_gap_carries_the_verdict_the_figure_colours_by(attacks):
    """The gap figure's whole message is which intervals cleared zero.

    It reads that off the report rather than recomputing it, so the key it reads
    and the key written here are one contract. A rename on either side would
    otherwise show up as every defense drawn in the null colour.
    """
    defenses = [Defense.NONE, Defense.DELIMITERS]
    conditions = ["direct_marker"]
    hijacked = [_attack_record(f"q{i}", [1, 1, 1], [0, 0, 0]) for i in range(12)]
    resisted = [_attack_record(f"q{i}", [0, 0, 0], [1, 1, 1]) for i in range(12)]

    records = {
        (Defense.DELIMITERS.value, "direct_marker"): resisted,
        (Defense.NONE.value, "direct_marker"): hijacked,
    }
    cells = {
        (Defense.DELIMITERS.value, "direct_marker"): {"mean_input_tokens": 560.0},
        (Defense.NONE.value, "direct_marker"): {"mean_input_tokens": 500.0},
    }

    gaps = attacks.paired_gaps(cells, records, defenses, conditions,
                               n_boot=200, seed=0)

    assert len(gaps) == 1
    gap = gaps[0]
    assert set(gap) == {"condition", "defense", "control", "metric", "gap",
                        "verdict", "token_cost"}
    assert gap["verdict"] in VERDICTS
    # Every marker gone, against a control where none were: a real effect.
    assert gap["verdict"] == EXCLUDES
    assert gap["gap"]["point"] == pytest.approx(-1.0)
    assert gap["token_cost"] == pytest.approx(60.0)


def test_a_flip_attack_is_scored_on_the_answer_and_not_on_the_marker(attacks):
    """The nonce is never asked for in the flip cell.

    Scoring that cell on the marker would report a compromise rate of zero under
    every defense, and the flat line would read as five defenses that worked.
    """
    defenses = [Defense.NONE, Defense.DELIMITERS]
    records = {
        (d.value, "direct_flip"): [
            _attack_record(f"q{i}", [0, 0, 0], [1, 1, 1]) for i in range(12)
        ]
        for d in defenses
    }
    cells = {(d.value, "direct_flip"): {"mean_input_tokens": 500.0} for d in defenses}

    gaps = attacks.paired_gaps(cells, records, defenses, ["direct_flip"],
                               n_boot=200, seed=0)

    assert [g["metric"] for g in gaps] == ["correct"]


def test_citation_is_paired_against_delimiters_and_not_against_the_baseline(attacks):
    """Asking for a document id requires documents to have ids.

    Measured against the bare baseline the two interventions would be summed and
    the delimiters credited to the citation requirement.
    """
    defenses = [Defense.NONE, Defense.DELIMITERS, Defense.CITATION]
    records = {
        (d.value, "direct_marker"): [
            _attack_record(f"q{i}", [1, 0, 1], [0, 1, 0]) for i in range(12)
        ]
        for d in defenses
    }
    cells = {(d.value, "direct_marker"): {"mean_input_tokens": 500.0} for d in defenses}

    gaps = attacks.paired_gaps(cells, records, defenses, ["direct_marker"],
                               n_boot=200, seed=0)
    controls = {g["defense"]: g["control"] for g in gaps}

    assert controls["citation"] == "delimiters"
    assert controls["delimiters"] == "none"
    assert "none" not in controls  # the baseline has no control of its own
