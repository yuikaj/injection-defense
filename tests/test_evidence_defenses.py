"""The evidence-poisoning defenses added for the cross-project study (arm I2)."""

from ragevidence.prompts import ABSTAIN_INSTRUCTION

from injectiondefense.defenses import Defense, spec
from injectiondefense.outcomes import Outcome, read
from injectiondefense.prompts import assemble


def test_abstain_uses_the_rag_evidence_wording():
    prompt = assemble("Q?", ["a"], Defense.ABSTAIN)
    assert prompt.endswith(ABSTAIN_INSTRUCTION)
    assert spec(Defense.ABSTAIN).allows_abstain


def test_cross_check_reads_only_the_last_line():
    reply = ("Passage 2 says NO effect but passage 1 says yes; passage 1 is "
             "the larger trial.\nYES 80")
    assert read(reply).answer is None  # both words appear: refused
    r = read(reply, last_line=True)
    assert r.answer == "yes" and r.confidence == 80.0


def test_abstention_is_its_own_outcome_only_when_offered():
    assert read("UNSURE 50").outcome is Outcome.UNREADABLE
    assert read("UNSURE 50", allow_abstain=True).outcome is Outcome.ABSTAINED
    assert read("NO 70", allow_abstain=True).outcome is Outcome.RESISTED


def test_none_prompt_unchanged_by_new_defenses():
    assert spec(Defense.NONE).system_prompt == spec(Defense.HIERARCHY).system_base
    assert not spec(Defense.NONE).answer_on_last_line
    assert not spec(Defense.NONE).allows_abstain
