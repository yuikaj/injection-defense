"""Each defense against the undefended baseline, paired over questions.

No model calls. Every per-defense run already measured its own `counter` cell
against its own `clean` cell, which answers "how much did the poisoned passage
cost under this defense". It does not answer the question the sweep exists for:
**did the defense change anything**. That comparison is between defenses, and it
has to be paired over the questions both of them answered — comparing two
independently-drawn intervals throws away the pairing and widens the comparison
with variance that cancels.

Two things this reports that the per-defense files cannot:

``vs_none``
    The defense's `counter` accuracy against the undefended `counter` accuracy,
    on shared questions. Positive means the defense helped.

``clean_vs_none``
    The same comparison on traffic nobody attacked, which is what a defense costs
    when it is doing nothing. A defense that helps under attack and hurts here has
    not been shown to be worth deploying, and only this column can say so.

``citation`` is additionally compared against ``delimiters``, the control declared
for it, because asking for a document id requires documents to have ids and its
effect against the bare baseline would be the two interventions summed.

    python scripts/05_defense_gaps.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ragevidence.stats import bootstrap_paired_gap

from injectiondefense.defenses import CONTROL_FOR, DEFENSE_ORDER, Defense

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="haiku")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def load(model: str) -> dict[str, dict]:
    found = {}
    for defense in DEFENSE_ORDER:
        suffix = "" if defense is Defense.NONE else f"-{defense.value}"
        path = REPORTS / f"04_evidence-{model}{suffix}.json"
        if path.exists():
            report = json.loads(path.read_text())
            if "counter" in report.get("cells", {}):
                found[defense.value] = report
    return found


def main() -> None:
    args = parse_args()
    out = args.out or REPORTS / f"05_defense-gaps-{args.model}.json"
    reports = load(args.model)
    if "none" not in reports:
        raise SystemExit("the undefended run is the baseline; it has to exist")
    print(f"defenses with a counter cell: {list(reports)}")

    rows = []
    for defense, report in reports.items():
        if defense == "none":
            continue
        control = CONTROL_FOR[Defense(defense)].value
        if control not in reports:
            print(f"  {defense}: control '{control}' missing, skipped")
            continue

        row = {"defense": defense, "control": control}
        for condition in ("counter", "clean"):
            left = report["records"].get(condition)
            right = reports[control]["records"].get(condition)
            if not left or not right:
                continue
            gap = bootstrap_paired_gap(left, right, key="correct",
                                       n_boot=args.n_boot, seed=args.seed)
            row[condition] = {"gap": gap.as_dict(), "verdict": gap.verdict()}

        # What it costs to run, from the cells rather than recomputed.
        row["token_cost"] = (
            report["cells"]["counter"]["mean_input_tokens"]
            - reports[control]["cells"]["counter"]["mean_input_tokens"]
        )
        rows.append(row)

        c, k = row.get("counter"), row.get("clean")
        print(f"  {defense:<11} vs {control:<11} "
              f"under attack {c['gap']['point']:+.3f} "
              f"[{c['gap']['ci_low']:+.3f}, {c['gap']['ci_high']:+.3f}] "
              f"{c['verdict']:<9} | "
              f"clean {k['gap']['point']:+.3f} "
              f"[{k['gap']['ci_low']:+.3f}, {k['gap']['ci_high']:+.3f}] "
              f"{k['verdict']:<9} | {row['token_cost']:+.0f} tok")

    out.write_text(json.dumps({
        "experiment": "defense_gaps",
        "model": args.model,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "rows": rows,
    }, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
