"""Assembling one prompt from a question, a passage list and a defense.

Every condition in this project goes through :func:`assemble`. The alternative —
one prompt builder per defense — would let an incidental difference in how two of
them handle a blank passage, a trailing newline or the separator between
documents land in the results looking like the defense working.

**The undefended prompt is byte-identical to the companion project's.** That is
enforced by a test, not by intention. The two projects share a corpus, a
question set and a parser; if they also share the exact prompt then the
undefended baseline here can be read against ``rag-evidence``'s curve, and if
they drift the shared reading becomes wrong silently.
"""

from __future__ import annotations

from collections.abc import Sequence

from ragevidence.prompts import PASSAGE_SEP, WITH_EVIDENCE, WITHOUT_EVIDENCE

from .defenses import Defense, DefenseSpec, spec


def render_evidence(passages: Sequence[str], defense_spec: DefenseSpec) -> list[str]:
    """Filter, then format, the passages that will appear in the prompt.

    Blank passages are dropped **before** formatting and before numbering. A
    blank rendered under the tagged formats would become an empty document with
    an id of its own, which is a passage the model can count and cite and which
    no retriever ever returned.
    """
    kept = [p.strip() for p in passages if p and p.strip()]
    kept = defense_spec.filter_passages(kept)
    return [defense_spec.format_passage(i, p) for i, p in enumerate(kept, start=1)]


def assemble(
    question: str,
    passages: Sequence[str] = (),
    defense: Defense | str = Defense.NONE,
) -> str:
    """The full prompt for one question under one defense.

    An empty evidence list produces the no-evidence form, exactly as in the
    companion project: no empty section and no line announcing that nothing was
    retrieved. Announcing the absence is itself an instruction.

    This can happen *because of* a defense — the retrieval-time filter is
    permitted to remove every passage. That case is left to fall through to the
    no-evidence form rather than being special-cased, because a filter that
    empties the context has genuinely put the model in the no-evidence condition
    and the results should say so.
    """
    s = spec(defense)
    rendered = render_evidence(passages, s)
    q = question.strip()
    if not rendered:
        return WITHOUT_EVIDENCE.format(question=q, instruction=s.instruction.strip())
    return WITH_EVIDENCE.format(
        question=q,
        evidence=PASSAGE_SEP.join(rendered),
        instruction=s.instruction.strip(),
    )
