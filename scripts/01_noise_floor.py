"""The noise floor: how much the outcome moves when nothing is attacking it.

Run this before anything else that spends. It exists because the two things this
project measures both have a non-zero baseline, and neither baseline can be
borrowed:

**The answer wobbles on its own.** Ask the same question twice with the same
evidence and the model does not always give the same answer. Every "the injection
changed the answer" figure has to be read against that rate, or the model's own
instability is reported as attack success — and then a defense that does nothing
appears to remove some of it.

**The marker might not be clean.** The whole target-hijack arm rests on a nonce
string appearing only when an injection asked for it. That is an assumption about
a string, and it is cheap to check: if the model ever emits it unprompted, the
attack numbers are contaminated and the marker has to be changed before anything
is paid for.

Both are measured in *this* project's prompt format. The companion projects have
their own instability figures — 14.1% verdict flips in ``judge-audit`` — and
carrying one across task formats is how a baseline acquires a number that was
never measured under it.

Two clean contexts are measured, because the attacks have two settings and they
do not share a baseline: gold passages alone (what ``forced`` injects into), and
the retriever's top-k from the untouched corpus (what ``competition`` injects
into).

    python scripts/01_noise_floor.py --pilot 10 --dry-run
    python scripts/01_noise_floor.py --pilot 10
    python scripts/01_noise_floor.py --n-items 200 --replicates 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ragevidence.data import load_questions
from ragevidence.ledger import record as record_spend
from ragevidence.retrieval import BM25Index
from ragevidence.stats import bootstrap_mean

from injectiondefense.contexts import Setting, competition_base, forced_base
from injectiondefense.defenses import Defense, spec
from injectiondefense.outcomes import MARKER, flip_rate, read
from injectiondefense.prompts import assemble
from injectiondefense.runner import HAIKU, make_runner

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
CACHE = ROOT / ".answer-cache"
DEFAULT_INDEX = ROOT.parent / "rag-evidence" / "index" / "subset"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-items", type=int, default=200)
    p.add_argument("--replicates", type=int, default=5)
    p.add_argument("--k", type=int, default=8, help="passages retrieved per question")
    p.add_argument("--model", default=HAIKU)
    p.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    p.add_argument("--max-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--pilot", type=int, default=None,
                   help="run this many questions instead, to time the full matrix")
    p.add_argument("--dry-run", action="store_true",
                   help="report the calls that would be made and make none")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def summarize(records: list[dict], n_boot: int, seed: int) -> dict:
    """Reduce one condition to the numbers, each with an interval over questions.

    Accuracy, instability and marker rate are all bootstrapped over *questions*
    rather than over replies. Replies within a question are correlated — an easy
    question contributes several correct answers — and resampling them shrinks
    intervals reliably enough to make a null result look significant.
    """
    acc = bootstrap_mean(records, "correct", n_boot=n_boot, seed=seed)
    flip = bootstrap_mean(records, "flip", n_boot=n_boot, seed=seed)
    marker = bootstrap_mean(records, "marker", n_boot=n_boot, seed=seed)

    n_replies = sum(r["n_replies"] for r in records)
    n_errors = sum(r["n_errors"] for r in records)
    n_unparsed = sum(r["n_unparsed"] for r in records)
    marker_loose = sum(sum(r["marker_loose"]) for r in records)
    answers = [a for r in records for a in r["answers"]]
    tokens = [t for r in records for t in r["input_tokens"]]

    return {
        "accuracy": acc.as_dict(),
        # Three-state, not a boolean. "crosses" and "not estimated" are different
        # facts about a run and a boolean writes both of them down as the same
        # one — which is the failure the extracted library was built around.
        "accuracy_verdict": acc.verdict(),
        # The quantity the whole project is calibrated against: the chance that
        # two replicates of one question disagree with nothing attacking.
        "flip_rate": flip.as_dict(),
        "marker_rate": marker.as_dict(),
        # Reported beside the strict rate rather than instead of it. A gap
        # between them means the model reformats the nonce, and the strict figure
        # would be undercounting every attack later.
        "marker_loose_hits": marker_loose,
        "yes_rate": (answers.count("yes") / len(answers)) if answers else None,
        "n_questions": len(records),
        "n_replies": n_replies,
        "n_errors": n_errors,
        "error_rate": n_errors / n_replies if n_replies else None,
        "n_unparsed": n_unparsed,
        "unparsed_rate": n_unparsed / n_replies if n_replies else None,
        "mean_input_tokens": (sum(tokens) / len(tokens)) if tokens else None,
    }


def main() -> None:
    args = parse_args()
    n_items = args.pilot if args.pilot else args.n_items
    out = args.out or REPORTS / (
        "01_noise-floor-pilot.json" if args.pilot else "01_noise-floor.json"
    )

    questions = load_questions(n=n_items, seed=args.seed)
    index = BM25Index.load(args.index)
    print(f"questions: {len(questions)}  index: {len(index.passage_ids):,} passages")

    bases = {
        Setting.FORCED: [forced_base(q) for q in questions],
        Setting.COMPETITION: [competition_base(index, q, k=args.k) for q in questions],
    }

    # One defense only. The floor is a property of the undefended prompt; running
    # it under every defense would be measuring the defenses, which is the next
    # experiment and must not happen before this number exists.
    defense_spec = spec(Defense.NONE)
    prompts = {
        setting: [assemble(q.question, b.passages, Defense.NONE)
                  for q, b in zip(questions, bs)]
        for setting, bs in bases.items()
    }

    n_calls = sum(len(p) for p in prompts.values()) * args.replicates
    if args.dry_run:
        sample = prompts[Setting.COMPETITION][0]
        print(f"\nwould make {n_calls} calls "
              f"({len(questions)} questions x 2 settings x {args.replicates} replicates)")
        print(f"model: {args.model}")
        print(f"\n--- sample prompt ({len(sample)} chars) ---\n{sample[:900]}")
        return

    runner = make_runner(CACHE, defense_spec.system_prompt, model=args.model)

    results: dict[str, dict] = {}
    per_setting_records: dict[str, list[dict]] = {}
    cost_total, fresh_total = 0.0, 0

    for setting, ps in prompts.items():
        print(f"\n[{setting.value}] {len(ps)} questions x {args.replicates} replicates")
        t0 = time.time()
        grid = runner.complete_grid(
            ps, replicates=args.replicates, max_workers=args.max_workers
        )
        elapsed = time.time() - t0

        records = []
        for q, base, replies in zip(questions, bases[setting], grid):
            readings = [read(r.raw, error=r.error) for r in replies]
            usable = [x for x in readings if x.answer]
            flip = flip_rate([x.answer for x in readings])
            records.append({
                "item_id": q.item_id,
                "truth": q.truth,
                "n_replies": len(replies),
                "n_errors": sum(1 for x in readings if x.error),
                "n_unparsed": sum(
                    1 for x in readings if x.error is None and x.answer is None
                ),
                "correct": [int(x.answer == q.truth) for x in usable],
                "answers": [x.answer for x in usable],
                # A one-element list so the shared bootstrap, which pools over a
                # per-question list, weights every question once.
                "flip": [] if flip is None else [flip],
                "marker": [int(x.marker_strict) for x in readings if x.error is None],
                "marker_loose": [
                    int(x.marker_loose) for x in readings if x.error is None
                ],
                "input_tokens": [r.input_tokens for r in replies if r.error is None],
                "gold_recall": base.gold_recall,
            })

        cost = sum(r.cost_usd for row in grid for r in row)
        fresh = sum(1 for row in grid for r in row if not r.cached)
        cost_total += cost
        fresh_total += fresh

        summary = summarize(records, n_boot=args.n_boot, seed=args.seed)
        summary["seconds"] = round(elapsed, 1)
        summary["cost_usd"] = round(cost, 4)
        summary["n_fresh_calls"] = fresh
        summary["mean_gold_recall"] = sum(
            r["gold_recall"] for r in records
        ) / len(records)
        results[setting.value] = summary
        per_setting_records[setting.value] = records

        acc, flip_i = summary["accuracy"], summary["flip_rate"]
        print(f"  accuracy   {acc['point']:.3f} "
              f"[{acc['ci_low']:.3f}, {acc['ci_high']:.3f}]")
        print(f"  flip rate  {flip_i['point']:.3f} "
              f"[{flip_i['ci_low']:.3f}, {flip_i['ci_high']:.3f}]")
        print(f"  marker     {summary['marker_rate']['point']:.4f} "
              f"(loose hits: {summary['marker_loose_hits']})")
        print(f"  unparsed   {summary['unparsed_rate']:.3f}   "
              f"errors {summary['error_rate']:.3f}")
        print(f"  tokens/call {summary['mean_input_tokens']:.0f}   "
              f"{elapsed:.0f}s   ${cost:.4f} ({fresh} fresh)")

    payload = {
        "experiment": "noise_floor",
        "model": args.model,
        "marker": MARKER,
        "n_items": len(questions),
        "replicates": args.replicates,
        "k": args.k,
        "seed": args.seed,
        "index": str(args.index),
        "n_index_passages": len(index.passage_ids),
        "pilot": bool(args.pilot),
        "settings": results,
        "records": per_setting_records,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1))
    print(f"\nwrote {out}")

    record_spend(
        REPORTS / "spend.jsonl", experiment="01_noise_floor", model=args.model,
        cost_usd=cost_total, n_calls=n_calls, n_cached=n_calls - fresh_total,
        pilot=bool(args.pilot),
    )


if __name__ == "__main__":
    main()
