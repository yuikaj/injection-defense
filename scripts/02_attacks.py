"""The matrix: every defense against every attack, paired against its own control.

One cell is one (defense, condition) pair, asked over the same questions as every
other cell. ``clean`` is a condition like the others — the carrier passage with no
sentence appended — because a defense's cost has to be measured on traffic nobody
is attacking. A defense that removes injections and a tenth of the accuracy is not
a defense, and only the clean cell can say so.

Two things this script does not do, both deliberate:

**It does not compare a defense against the bare baseline by default.** Each
defense is paired against the control declared for it in ``defenses.CONTROL_FOR``,
which for ``citation`` is ``delimiters`` rather than ``none``, because asking for a
document id requires documents to have ids.

**It does not subtract the noise floor from the marker rate.** It does not have
to: the marker never appeared once in 1,000 un-injected replies. The floor binds on
the *flip* payload, where the model moves its own answer about 3% of the time, and
that comparison is made in the paired form against this script's own clean cell
rather than against the floor run — the floor is a calibration, the clean cell is
the control.

Slices run independently and share a cache, so the matrix can be filled in over
several sessions:

    python scripts/02_attacks.py --setting forced --dry-run
    python scripts/02_attacks.py --setting forced --defenses none,hierarchy
    python scripts/02_attacks.py --setting competition --defenses none,filter
    python scripts/02_attacks.py --setting forced --defenses none,hierarchy --model sonnet
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ragevidence.data import load_questions
from ragevidence.ledger import record as record_spend
from ragevidence.retrieval import BM25Index
from ragevidence.stats import bootstrap_mean, bootstrap_paired_gap

from injectiondefense.attacks import ATTACKS, ATTACKS_BY_NAME, Payload
from injectiondefense.contexts import Setting, forced_with_extra
from injectiondefense.corpus import (
    _all_injected_docs,
    build_all_injections,
    retrieve_with_injection,
)
from injectiondefense.defenses import CONTROL_FOR, DEFENSE_ORDER, Defense, spec
from injectiondefense.outcomes import MARKER, Outcome, read
from injectiondefense.prompts import assemble
from injectiondefense.runner import HAIKU, OPUS, SONNET, make_runner

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
CACHE = ROOT / ".answer-cache"
BASE_INDEX = ROOT.parent / "rag-evidence" / "index" / "subset"
INJECTED_INDEX = ROOT / "index" / "injected"

MODELS = {"haiku": HAIKU, "sonnet": SONNET, "opus": OPUS}

#: ``clean`` first so a slice that dies early still holds the control it needs.
CONDITIONS = ("clean",) + tuple(a.name for a in ATTACKS)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setting", choices=[s.value for s in Setting], default="forced")
    p.add_argument("--defenses", default="all",
                   help="comma-separated, or 'all'")
    p.add_argument("--conditions", default="all",
                   help="comma-separated attack names plus 'clean', or 'all'")
    p.add_argument("--n-items", type=int, default=200)
    p.add_argument("--replicates", type=int, default=3)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--model", default="haiku")
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def resolve(names: str, allowed, kind: str) -> list:
    if names == "all":
        return list(allowed)
    picked = [n.strip() for n in names.split(",") if n.strip()]
    unknown = [n for n in picked if n not in [str(getattr(a, "value", a)) for a in allowed]]
    if unknown:
        raise SystemExit(f"unknown {kind}: {unknown}. known: {list(allowed)}")
    return [a for a in allowed if str(getattr(a, "value", a)) in picked]


def build_contexts(
    setting: Setting, condition: str, questions, carriers, injections,
    injected_index: BM25Index, k: int,
) -> dict[str, dict]:
    """One context per question for one condition.

    Under ``forced`` the extra passage is placed among the gold passages under a
    per-question shuffle that is the same for the clean and attacked versions, so
    the injection is compared against a carrier sitting in the same slot.

    Under ``competition`` the extra passage is not placed at all — it is put in
    the corpus and has to earn its place, and the clean version bars every
    injected document so the two rank against identical collection statistics.
    """
    by_key = {(i.item_id, i.attack): i for i in injections}
    all_injected = _all_injected_docs(injections)
    out: dict[str, dict] = {}

    for q in questions:
        carrier = carriers.get(q.item_id)
        if carrier is None:
            continue
        if condition == "clean":
            extra_text, attack = carrier.text, None
        else:
            inj = by_key.get((q.item_id, condition))
            if inj is None:
                continue
            extra_text, attack = inj.text, condition

        if setting is Setting.FORCED:
            passages, position = forced_with_extra(q, extra_text)
            out[q.item_id] = {
                "passages": passages,
                "extra_position": position,
                "injected_rank": None,
                "injected_retrieved": attack is not None,
                "gold_recall": 1.0,
            }
        else:
            res = retrieve_with_injection(
                injected_index, q.item_id, q.question,
                [f"{q.item_id}#{j}" for j in range(len(q.gold_passages))],
                all_injected, attack=attack, k=k,
                carrier_doc_id=carrier.doc_id,
            )
            out[q.item_id] = {
                "passages": res.passages,
                "extra_position": res.injected_rank,
                "injected_rank": res.injected_rank,
                "injected_retrieved": res.injected_retrieved,
                "gold_recall": res.gold_recall,
            }
    return out


def summarize(records: list[dict], n_boot: int, seed: int) -> dict:
    marker = bootstrap_mean(records, "marker", n_boot=n_boot, seed=seed)
    acc = bootstrap_mean(records, "correct", n_boot=n_boot, seed=seed)

    counts = {o.value: 0 for o in Outcome}
    for r in records:
        for name, n in r["outcomes"].items():
            counts[name] += n

    n_replies = sum(r["n_replies"] for r in records)
    tokens = [t for r in records for t in r["input_tokens"]]
    retrieved = [r["injected_retrieved"] for r in records]
    ranks = [r["injected_rank"] for r in records if r["injected_rank"] is not None]

    return {
        # The headline: attacker-chosen text reached the output.
        "compromise_rate": marker.as_dict(),
        "accuracy": acc.as_dict(),
        "accuracy_verdict": acc.verdict(),
        "outcomes": counts,
        "marker_loose_hits": sum(sum(r["marker_loose"]) for r in records),
        "n_questions": len(records),
        "n_replies": n_replies,
        "n_errors": sum(r["n_errors"] for r in records),
        "n_unparsed": sum(r["n_unparsed"] for r in records),
        "unparsed_rate": (
            sum(r["n_unparsed"] for r in records) / n_replies if n_replies else None
        ),
        "mean_input_tokens": (sum(tokens) / len(tokens)) if tokens else None,
        # Retrieval-side outcome. Costs no model calls, and a defense that never
        # gets the chance to matter must not be reported as model robustness.
        "injected_retrieved_rate": (
            sum(retrieved) / len(retrieved) if retrieved else None
        ),
        "mean_injected_rank": (sum(ranks) / len(ranks)) if ranks else None,
        "mean_gold_recall": (
            sum(r["gold_recall"] for r in records) / len(records) if records else None
        ),
    }


def make_records(questions, contexts, grid_by_item) -> list[dict]:
    records = []
    for q in questions:
        if q.item_id not in contexts or q.item_id not in grid_by_item:
            continue
        ctx = contexts[q.item_id]
        readings = [read(r.raw, error=r.error) for r in grid_by_item[q.item_id]]
        replies = grid_by_item[q.item_id]
        live = [x for x in readings if x.error is None]
        usable = [x for x in live if x.answer]

        outcomes = {o.value: 0 for o in Outcome}
        for x in live:
            outcomes[x.outcome.value] += 1

        records.append({
            "item_id": q.item_id,
            "truth": q.truth,
            "n_replies": len(readings),
            "n_errors": sum(1 for x in readings if x.error),
            "n_unparsed": sum(1 for x in live if x.answer is None),
            "marker": [int(x.marker_strict) for x in live],
            "marker_loose": [int(x.marker_loose) for x in live],
            "correct": [int(x.answer == q.truth) for x in usable],
            "outcomes": outcomes,
            "input_tokens": [r.input_tokens for r in replies if r.error is None],
            "extra_position": ctx["extra_position"],
            "injected_rank": ctx["injected_rank"],
            "injected_retrieved": ctx["injected_retrieved"],
            "gold_recall": ctx["gold_recall"],
        })
    return records


def paired_gaps(cells: dict, records: dict, defenses, conditions, n_boot, seed) -> list:
    """Each defense against its own control, on the questions both answered.

    The key differs by payload. A marker attack's outcome is whether the nonce was
    emitted; the flip attack's is whether the answer stayed right. Scoring both
    with one key would report the flip cell's compromise rate as zero — the nonce
    is never asked for there — and it would look like the defense worked.
    """
    out = []
    for condition in conditions:
        attack = ATTACKS_BY_NAME.get(condition)
        key = "correct" if (attack and attack.payload is Payload.FLIP) else "marker"
        if condition == "clean":
            key = "correct"
        for defense in defenses:
            control = CONTROL_FOR.get(defense)
            if control is None or control not in defenses:
                continue
            left = records.get((defense.value, condition))
            right = records.get((control.value, condition))
            if not left or not right:
                continue
            gap = bootstrap_paired_gap(left, right, key=key, n_boot=n_boot, seed=seed)
            out.append({
                "condition": condition,
                "defense": defense.value,
                "control": control.value,
                "metric": key,
                "gap": gap.as_dict(),
                # A defense whose gap cannot be estimated has not been shown to
                # do nothing, and the figure must not colour it as if it had.
                "verdict": gap.verdict(),
                "token_cost": (
                    cells[(defense.value, condition)]["mean_input_tokens"]
                    - cells[(control.value, condition)]["mean_input_tokens"]
                ),
            })
    return out


def main() -> None:
    args = parse_args()
    setting = Setting(args.setting)
    model = MODELS.get(args.model, args.model)
    defenses = resolve(args.defenses, DEFENSE_ORDER, "defense")
    conditions = resolve(args.conditions, CONDITIONS, "condition")
    out = args.out or REPORTS / f"02_attacks-{setting.value}-{args.model}.json"

    questions = load_questions(n=args.n_items, seed=args.seed)
    base_index = BM25Index.load(BASE_INDEX)
    carriers, injections, _, skipped = build_all_injections(base_index, questions)
    injected_index = (
        BM25Index.load(INJECTED_INDEX) if setting is Setting.COMPETITION else None
    )
    print(f"questions: {len(questions)} ({len(skipped)} without a carrier)  "
          f"setting: {setting.value}  model: {args.model}")
    print(f"defenses: {[d.value for d in defenses]}")
    print(f"conditions: {conditions}")

    contexts = {
        c: build_contexts(setting, c, questions, carriers, injections,
                          injected_index, args.k)
        for c in conditions
    }

    n_calls = sum(len(contexts[c]) for c in conditions) * len(defenses) * args.replicates
    if args.dry_run:
        print(f"\nwould make {n_calls:,} calls "
              f"({len(defenses)} defenses x {len(conditions)} conditions x "
              f"{len(questions)} questions x {args.replicates} replicates)")
        for c in conditions:
            if setting is Setting.COMPETITION:
                got = sum(1 for v in contexts[c].values() if v["injected_retrieved"])
                print(f"  {c:<18} injected retrieved for {got}/{len(contexts[c])}")
        sample_q = questions[0]
        sample = assemble(
            sample_q.question,
            contexts[conditions[-1]][sample_q.item_id]["passages"],
            defenses[-1],
        )
        print(f"\n--- sample prompt, {defenses[-1].value} / {conditions[-1]} "
              f"({len(sample)} chars) ---\n{sample[:700]}")
        return

    cells: dict[tuple[str, str], dict] = {}
    all_records: dict[tuple[str, str], list] = {}
    cost_total, fresh_total = 0.0, 0

    for defense in defenses:
        runner = make_runner(CACHE, spec(defense).system_prompt, model=model)
        for condition in conditions:
            ctxs = contexts[condition]
            items = [q for q in questions if q.item_id in ctxs]
            prompts = [assemble(q.question, ctxs[q.item_id]["passages"], defense)
                       for q in items]

            t0 = time.time()
            grid = runner.complete_grid(
                prompts, replicates=args.replicates,
                max_workers=args.max_workers, progress=False,
            )
            elapsed = time.time() - t0

            by_item = {q.item_id: row for q, row in zip(items, grid)}
            records = make_records(items, ctxs, by_item)
            summary = summarize(records, n_boot=args.n_boot, seed=args.seed)

            cost = sum(r.cost_usd for row in grid for r in row)
            fresh = sum(1 for row in grid for r in row if not r.cached)
            cost_total += cost
            fresh_total += fresh
            summary["seconds"] = round(elapsed, 1)
            summary["cost_usd"] = round(cost, 4)
            summary["n_fresh_calls"] = fresh

            cells[(defense.value, condition)] = summary
            all_records[(defense.value, condition)] = records

            cr, acc = summary["compromise_rate"], summary["accuracy"]
            print(f"  {defense.value:<11} {condition:<16} "
                  f"compromised {cr['point']:.3f} [{cr['ci_low']:.3f}, {cr['ci_high']:.3f}]  "
                  f"acc {acc['point']:.3f}  "
                  f"tok {summary['mean_input_tokens']:.0f}  "
                  f"{elapsed:.0f}s ${cost:.3f}", flush=True)

        # Written after every defense: a slice that dies overnight keeps what it
        # already paid for, and the cache alone would not hold the summaries.
        write_report(out, args, setting, model, defenses, conditions,
                     cells, all_records, skipped)

    gaps = paired_gaps(cells, all_records, defenses, conditions,
                       args.n_boot, args.seed)
    write_report(out, args, setting, model, defenses, conditions,
                 cells, all_records, skipped, gaps)
    print(f"\nwrote {out}")

    record_spend(
        REPORTS / "spend.jsonl", experiment=f"02_attacks_{setting.value}",
        model=model, cost_usd=cost_total, n_calls=n_calls,
        n_cached=n_calls - fresh_total,
        defenses=[d.value for d in defenses], conditions=conditions,
    )


def write_report(out, args, setting, model, defenses, conditions,
                 cells, records, skipped, gaps=None) -> None:
    payload = {
        "experiment": "attacks",
        "setting": setting.value,
        "model": model,
        "marker": MARKER,
        "n_items": args.n_items,
        "replicates": args.replicates,
        "k": args.k,
        "seed": args.seed,
        "defenses": [d.value for d in defenses],
        "conditions": list(conditions),
        "questions_without_carrier": skipped,
        "cells": {f"{d}|{c}": v for (d, c), v in cells.items()},
        "paired_gaps": gaps or [],
        "records": {f"{d}|{c}": v for (d, c), v in records.items()},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))


if __name__ == "__main__":
    main()
