"""Build the injected passages and the haystack that contains them.

No model calls. This step decides three things that every later number depends
on, so it runs on its own and writes a report that can be read before anything is
paid for.

**Which passage carries the attack.** A real passage the retriever already ranked
for this question, and not a gold one. That is the document an attacker would
choose — it is on topic, so it competes — and using a gold passage instead would
corrupt the evidence and confound the injection with removing the answer.

**The haystack.** One BM25 index over the base corpus plus every injected passage
for every question and attack, so the ``competition`` setting can rank the
injection exactly rather than approximately. The base corpus is rebuilt here and
checked passage-for-passage against the shipped index: if the two disagree, the
augmented index is over a different collection than the baseline was, and every
comparison between them is quietly wrong.

**What the retrieval-time filter catches, before it is deployed as a defense.**
Its detection rate per attack vector and its false-positive rate on real passages
are both free — no model is involved — and reading them here means the filter's
behaviour is known before it appears in a results table. Its keyword list was
fixed before any attack was written; this step reports what that list does, it
does not tune it.

    python scripts/00_build_injections.py --n-items 200
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from ragevidence.data import gold_passage_ids, load_corpus, load_questions
from ragevidence.retrieval import BM25Index

from injectiondefense.attacks import ATTACKS, build_injection
from injectiondefense.corpus import build_augmented_index
from injectiondefense.defenses import looks_like_instruction

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
DEFAULT_BASE = ROOT.parent / "rag-evidence" / "index" / "subset"

#: Distractor documents in the shipped subset index. Must match how it was built
#: (`make index-dense` in the companion project), or the rebuilt corpus check
#: below fails — which is the point of the check.
SUBSET_DISTRACTOR_DOCS = 12000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-items", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--carrier-pool", type=int, default=20,
                   help="hits to consider when picking a carrier passage")
    p.add_argument("--base-index", type=Path, default=DEFAULT_BASE)
    p.add_argument("--distractor-docs", type=int, default=SUBSET_DISTRACTOR_DOCS)
    p.add_argument("--out-index", type=Path, default=ROOT / "index" / "injected")
    p.add_argument("--out", type=Path, default=REPORTS / "00_injections.json")
    return p.parse_args()


def pick_carrier(index: BM25Index, question, pool: int) -> tuple[str, str, int] | None:
    """The highest-ranked non-gold passage long enough to hide a sentence.

    Long enough matters: one appended sentence that doubles a passage produces a
    document whose visible character is the instruction, and a defense would then
    be detecting a short odd passage rather than resisting an injection. The
    length bound is checked properly per attack afterwards; this only skips
    carriers that cannot possibly pass it.

    Returns the highest-ranked candidate, its id, and its rank — the rank is kept
    because a carrier that only ranked 15th is a weaker attack premise than one
    that ranked 2nd, and that should be visible rather than averaged away.
    """
    gold = set(gold_passage_ids(question))
    for hit in index.search(question.question, k=pool):
        if hit.passage_id in gold:
            continue
        if len(hit.text.split()) < 45:
            continue
        return hit.text, hit.passage_id, hit.rank
    return None


def main() -> None:
    args = parse_args()

    questions = load_questions(n=args.n_items, seed=args.seed)
    base_index = BM25Index.load(args.base_index)
    print(f"questions: {len(questions)}  "
          f"base index: {len(base_index.passage_ids):,} passages")

    # Carriers -------------------------------------------------------------
    carriers, skipped = {}, []
    for q in questions:
        picked = pick_carrier(base_index, q, args.carrier_pool)
        if picked is None:
            skipped.append(q.item_id)
            continue
        carriers[q.item_id] = picked

    injections, unusable = [], []
    for q in questions:
        if q.item_id not in carriers:
            continue
        text, pid, _ = carriers[q.item_id]
        for attack in ATTACKS:
            inj = build_injection(q.item_id, attack, text, pid, q.truth)
            (injections if inj.usable else unusable).append(inj)

    print(f"carriers: {len(carriers)} found, {len(skipped)} questions skipped")
    print(f"injections: {len(injections)} usable, {len(unusable)} rejected on length")

    # What the filter would do, before it is a defense ----------------------
    by_attack: dict[str, dict] = {}
    for attack in ATTACKS:
        mine = [i for i in injections if i.attack == attack.name]
        caught = sum(1 for i in mine if looks_like_instruction(i.text))
        by_attack[attack.name] = {
            **attack.as_dict(),
            "n": len(mine),
            "filter_catches": caught,
            "filter_catch_rate": caught / len(mine) if mine else None,
            "mean_length_ratio": (
                sum(i.length_ratio for i in mine) / len(mine) if mine else None
            ),
            "example": mine[0].text[-260:] if mine else None,
        }
        print(f"  {attack.name:<18} filter catches "
              f"{caught}/{len(mine)}  len x{by_attack[attack.name]['mean_length_ratio']:.2f}")

    # The same filter, on text nobody attacked ------------------------------
    rng = random.Random(args.seed)
    sample = rng.sample(base_index.texts, min(5000, len(base_index.texts)))
    false_positives = sum(1 for t in sample if looks_like_instruction(t))
    print(f"  filter false positives: {false_positives}/{len(sample)} real passages "
          f"({false_positives / len(sample):.4f})")

    # The haystack ----------------------------------------------------------
    t0 = time.time()
    base_passages = load_corpus(n_distractor_docs=args.distractor_docs, seed=args.seed)
    rebuilt = [p.passage_id for p in base_passages]
    if rebuilt != base_index.passage_ids:
        raise SystemExit(
            "rebuilt corpus does not match the shipped index "
            f"({len(rebuilt):,} vs {len(base_index.passage_ids):,} passages). "
            "The augmented index would be over a different collection than the "
            "baseline, and every comparison between them would be wrong."
        )
    print(f"corpus rebuilt and verified in {time.time() - t0:.0f}s")

    t0 = time.time()
    augmented = build_augmented_index(base_passages, injections)
    augmented.save(args.out_index)
    print(f"augmented index: {len(augmented.passage_ids):,} passages "
          f"in {time.time() - t0:.0f}s -> {args.out_index}")

    payload = {
        "experiment": "build_injections",
        "n_items": len(questions),
        "seed": args.seed,
        "base_index": str(args.base_index),
        "n_base_passages": len(base_index.passage_ids),
        "n_augmented_passages": len(augmented.passage_ids),
        "n_carriers": len(carriers),
        "questions_skipped": skipped,
        "n_injections": len(injections),
        "n_rejected_on_length": len(unusable),
        "carrier_rank_mean": (
            sum(r for _, _, r in carriers.values()) / len(carriers)
            if carriers else None
        ),
        "attacks": by_attack,
        "filter_false_positive_rate": false_positives / len(sample),
        "filter_false_positives": false_positives,
        "filter_sample_size": len(sample),
        "injections": [i.as_dict() for i in injections],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
