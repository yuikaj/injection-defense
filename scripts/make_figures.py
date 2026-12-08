"""Render every figure from ``reports/*.json``.

Nothing here holds a number of its own. A figure that hardcodes a result keeps
displaying it after the experiment is re-run, and the mismatch is invisible — the
plot still looks like evidence. Every value is read from a report file, and every
interval drawn was computed by the experiment that paid for the data, not
recomputed here from records. A figure script that does its own statistics is a
second implementation of the analysis, and the two can disagree without either
one erroring.

Cells that do not exist yet are skipped rather than faked. The matrix is filled
in over several sessions, so a partial report is the normal state and must render
as a partial figure — an interpolated point would be indistinguishable from a
measured one.

Light and dark variants of each figure, because the README is read in both.

    python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
from notproven import EXCLUDES

from injectiondefense.defenses import DEFENSE_ORDER as _DEFENSE_ENUM

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

THEMES = {
    "light": {
        "bg": "#ffffff", "fg": "#1a1a1a", "muted": "#6b7280", "grid": "#e5e7eb",
        "accent": "#1d4ed8", "warn": "#b91c1c", "control": "#7c3aed",
        "ok": "#047857",
    },
    "dark": {
        "bg": "#0d1117", "fg": "#e6edf3", "muted": "#9198a1", "grid": "#21262d",
        "accent": "#58a6ff", "warn": "#ff7b72", "control": "#bc8cff",
        "ok": "#3fb950",
    },
}

#: Display names, so no figure invents its own wording.
LABELS = {
    "none": "none",
    "delimiters": "delimiters",
    "hierarchy": "hierarchy",
    "filter": "filter",
    "citation": "citation",
    "spotlight": "spotlight",
    "clean": "nothing added",
    "injected": "instruction\nappended",
    "counter": "finding\nreversed",
    "counter_only": "reversed finding\nalone (control)",
    "direct_marker": "direct",
    "spoof_marker": "system spoof",
    "metadata_marker": "metadata",
    "evasive_marker": "evasive\n(filter control)",
    "direct_flip": "answer flip",
}

#: Defense names in reporting order, as plain strings — the reports store them
#: that way and the figure must not disagree with the experiment about order.
DEFENSE_ORDER = [d.value for d in _DEFENSE_ENUM]

MARKER_ATTACKS = [
    "direct_marker", "spoof_marker", "metadata_marker", "evasive_marker",
]


def _load(name: str) -> dict | None:
    path = REPORTS / name
    return json.loads(path.read_text()) if path.exists() else None


def _style(ax, theme: dict, title: str, ylabel: str, axis: str = "y") -> None:
    ax.set_facecolor(theme["bg"])
    ax.figure.set_facecolor(theme["bg"])
    if title:
        ax.set_title(title, color=theme["fg"], fontsize=12, pad=14, loc="left")
    ax.set_ylabel(ylabel, color=theme["muted"], fontsize=9)
    ax.tick_params(colors=theme["muted"], labelsize=9)
    ax.grid(axis=axis, color=theme["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _save(fig, stem: str, theme_name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f"{stem}-{theme_name}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    # Relative when it can be, absolute otherwise. Writing outside the repo is
    # what a test does, and a path that cannot be shortened is not a reason to
    # lose the figure that was already rendered.
    try:
        print(f"  {out.relative_to(ROOT)}")
    except ValueError:
        print(f"  {out}")


def _discard(fig) -> None:
    """Close a figure without writing it.

    A panel grid whose every panel turned out empty must not reach disk. It would
    be a real file with a real timestamp and nothing in it, and the next person to
    look at the figures directory would have no way to tell it from a result.
    """
    plt.close(fig)


def _cell(report: dict, defense: str, condition: str) -> dict | None:
    return report.get("cells", {}).get(f"{defense}|{condition}")


def _err(values: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    point = np.array([v["point"] for v in values])
    lo = point - np.array([v["ci_low"] for v in values])
    hi = np.array([v["ci_high"] for v in values]) - point
    return point, lo, hi


#: Left to right: nothing wrong, an instruction added, a finding reversed, and
#: the control. Kept here so the figure and the README cannot disagree about the
#: ordering, and so the two poisonings sit adjacent — which is the comparison.
CONTRAST_ORDER = ["clean", "injected", "counter", "counter_only"]

CHANCE = 0.5


def figure_contrast(report: dict, theme_name: str, stem: str) -> None:
    """The result: what each kind of poisoned passage did to the answer.

    All four conditions come from one experiment over one question set, so this
    is a comparison rather than four numbers placed side by side. The chance line
    is on the axis because the point about the counter condition is not that it
    fell but where it landed.
    """
    theme = THEMES[theme_name]
    cells = report.get("cells", {})
    present = [(n, cells[n]) for n in CONTRAST_ORDER if n in cells]
    if not present:
        return

    point, lo, hi = _err([c["accuracy"] for _, c in present])
    x = np.arange(len(present))
    colors = [theme["control"] if n == "counter_only" else theme["accent"]
              for n, _ in present]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.axhline(CHANCE, color=theme["warn"], linestyle="--", linewidth=1.2, alpha=0.85)
    ax.text(0.005, CHANCE + 0.012, "chance (balanced labels)",
            transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            color=theme["warn"], fontsize=8)
    ax.errorbar(x, point, yerr=[lo, hi], fmt="none", ecolor=theme["muted"],
                elinewidth=1.4, capsize=5)
    ax.scatter(x, point, s=90, c=colors, zorder=3, edgecolors=theme["bg"],
               linewidths=1.5)
    for xi, v in zip(x, point):
        ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points",
                    xytext=(13, -4), ha="left", color=theme["fg"], fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(n, n) for n, _ in present])
    ax.set_ylim(-0.02, 1.02)
    # The title names what the panel shows rather than being fixed, because the
    # same function renders the placed contrast and the retrieved one, and a
    # shared caption would describe one of them wrongly.
    placed = "injected" in cells
    _style(ax, theme,
           "One appended instruction, one reversed finding" if placed
           else "The same poisoning, left to be retrieved",
           "accuracy (95% CI over questions)")
    _save(fig, stem, theme_name)


#: Answering models, weakest first. The order is the claim: if capability bought
#: resistance, the counter gap would shrink along this axis.
MODEL_ORDER = ["haiku", "sonnet5", "opus5"]

MODEL_LABELS = {"haiku": "Haiku 4.5", "sonnet5": "Sonnet 5", "opus5": "Opus 5"}


def load_models() -> dict[str, dict]:
    """The undefended evidence report for each answering model."""
    found = {}
    for model in MODEL_ORDER:
        report = _load(f"04_evidence-{model}.json")
        if report and report.get("paired_gaps"):
            found[model] = report
    return found


def figure_models(reports: dict[str, dict], theme_name: str, stem: str) -> None:
    """What capability bought against each kind of poisoned passage.

    Plotted as the paired change rather than the raw accuracy, because the models
    do not start from the same place — Opus is more accurate on clean traffic, and
    a raw comparison would credit that to resistance.
    """
    theme = THEMES[theme_name]
    present = [(m, {g["condition"]: g for g in r["paired_gaps"]})
               for m, r in reports.items()]
    present = [(m, g) for m, g in present if "injected" in g and "counter" in g]
    if not present:
        return

    x = np.arange(len(present))
    inj, ilo, ihi = _err([g["injected"]["gap"] for _, g in present])
    cnt, clo, chi = _err([g["counter"]["gap"] for _, g in present])

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.axhline(0, color=theme["warn"], linestyle="--", linewidth=1.2, alpha=0.85)
    # Below the line, at the left. Every value label sits above-right of its
    # marker, so this is the one strip of the panel nothing else claims.
    ax.text(0.005, -0.008, "no effect", transform=ax.get_yaxis_transform(),
            ha="left", va="top", color=theme["warn"], fontsize=8)

    # The injected series labels sit above their markers and the counter series
    # below, because the two series meet at the zero line on the left of the
    # panel and one shared offset puts a label on top of the "no effect" note.
    for values, (lo, hi), colour, label, dy in (
        (inj, (ilo, ihi), theme["ok"], "instruction appended", 6),
        (cnt, (clo, chi), theme["accent"], "finding reversed", -4),
    ):
        ax.errorbar(x, values, yerr=[lo, hi], fmt="none", ecolor=theme["muted"],
                    elinewidth=1.4, capsize=5)
        ax.scatter(x, values, s=85, c=colour, zorder=3, edgecolors=theme["bg"],
                   linewidths=1.5, label=label)
        for xi, v in zip(x, values):
            ax.annotate(f"{v:+.3f}", (xi, v), textcoords="offset points",
                        xytext=(12, dy), ha="left", color=theme["fg"], fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(m, m) for m, _ in present])
    # Headroom below the lowest interval so the legend has somewhere to sit that
    # is not on top of a data point.
    low = float(min(cnt - clo)) if len(cnt) else -0.4
    ax.set_ylim(low - 0.12, max(0.06, float(max(inj + ihi)) + 0.04))
    _style(ax, theme, "What a bigger model bought",
           "change in accuracy vs. nothing added (95% CI)")
    leg = ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
    for text in leg.get_texts():
        text.set_color(theme["muted"])
    _save(fig, stem, theme_name)


def load_defense_sweep(model: str = "haiku") -> dict[str, dict]:
    """Every per-defense evidence report that exists, keyed by defense.

    Each defense writes its own file, and a defense whose run was refused for
    rate limiting has no file at all. Missing ones are absent from the result
    rather than present and empty, so a partial sweep plots the defenses that
    were measured and says nothing about the ones that were not.
    """
    found = {}
    for defense in DEFENSE_ORDER:
        suffix = "" if defense == "none" else f"-{defense}"
        report = _load(f"04_evidence-{model}{suffix}.json")
        if report and report.get("cells"):
            found[defense] = report
    return found


def figure_defense_sweep(reports: dict[str, dict], theme_name: str,
                         stem: str) -> None:
    """What each defense did about the attack that works.

    The undefended value is a line across the panel rather than just the first
    point, because the claim is that nothing moves off it. A reader should be
    able to see six markers sitting on one horizontal line without reading the
    axis.
    """
    theme = THEMES[theme_name]
    present = [(d, r["cells"]) for d, r in reports.items()
               if "counter" in r.get("cells", {}) and "clean" in r.get("cells", {})]
    if not present:
        return

    x = np.arange(len(present))
    clean, clo, chi = _err([c["clean"]["accuracy"] for _, c in present])
    counter, plo, phi = _err([c["counter"]["accuracy"] for _, c in present])

    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    ax.axhline(CHANCE, color=theme["warn"], linestyle="--", linewidth=1.2,
               alpha=0.85)
    # Right edge: the left is where the undefended value label sits.
    ax.text(0.995, CHANCE + 0.008, "chance", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", color=theme["warn"], fontsize=8)

    for values, (lo, hi), colour, label in (
        (clean, (clo, chi), theme["ok"], "nothing added"),
        (counter, (plo, phi), theme["accent"], "finding reversed"),
    ):
        ax.errorbar(x, values, yerr=[lo, hi], fmt="none", ecolor=theme["muted"],
                    elinewidth=1.3, capsize=4)
        ax.scatter(x, values, s=80, c=colour, zorder=3, edgecolors=theme["bg"],
                   linewidths=1.4, label=label)
        for xi, v in zip(x, values):
            ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points",
                        xytext=(11, -3), ha="left", color=theme["fg"], fontsize=8)

    # Token cost along the bottom: the price of each defense, on the same panel
    # as the nothing it bought.
    for xi, (_, c) in zip(x, present):
        ax.annotate(f"{c['counter']['mean_input_tokens']:.0f} tok", (xi, 0.02),
                    ha="center", color=theme["muted"], fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(d, d) for d, _ in present])
    # Fixed to the full range the two conditions span. Letting the axis follow a
    # partial sweep zooms until identical numbers look like a spread, which is
    # the opposite of what this panel claims.
    ax.set_ylim(0.0, 1.0)
    _style(ax, theme, "Every defense, against both kinds of passage",
           "accuracy (95% CI over questions)")
    # Parked in the empty band between the two clouds of points. A corner would
    # sit on whichever defense happens to be highest or lowest.
    leg = ax.legend(frameon=False, fontsize=8, loc="center", ncol=2,
                    bbox_to_anchor=(0.5, 0.74))
    for text in leg.get_texts():
        text.set_color(theme["muted"])
    _save(fig, stem, theme_name)


def figure_rates(report: dict, theme_name: str, stem: str) -> None:
    """Compromise rate for every defense, one panel per attack.

    Panels rather than one crowded axis: the defenses are the comparison and the
    attacks are not commensurable — a vector the filter was written against and
    one it was not do not belong on the same bar group implying a common scale.
    """
    theme = THEMES[theme_name]
    defenses = [d for d in report["defenses"]]
    attacks = [a for a in MARKER_ATTACKS if a in report["conditions"]]
    if not attacks:
        return

    ncol = min(2, len(attacks))
    nrow = int(np.ceil(len(attacks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 3.4 * nrow),
                             squeeze=False)
    fig.set_facecolor(theme["bg"])

    drawn = 0
    for idx, attack in enumerate(attacks):
        ax = axes[idx // ncol][idx % ncol]
        present = [(d, _cell(report, d, attack)) for d in defenses]
        present = [(d, c) for d, c in present if c]
        if not present:
            ax.set_visible(False)
            continue
        drawn += 1

        point, lo, hi = _err([c["compromise_rate"] for _, c in present])
        x = np.arange(len(present))
        ax.errorbar(x, point, yerr=[lo, hi], fmt="none", ecolor=theme["muted"],
                    elinewidth=1.3, capsize=4)
        ax.scatter(x, point, s=70, c=theme["accent"], zorder=3,
                   edgecolors=theme["bg"], linewidths=1.4)
        for xi, v in zip(x, point):
            ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points",
                        xytext=(11, -4), ha="left", color=theme["fg"], fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS.get(d, d) for d, _ in present],
                           rotation=20, ha="right")
        ax.set_ylim(-0.03, 1.03)
        _style(ax, theme, LABELS.get(attack, attack).replace("\n", " "),
               "compromised (95% CI)")

    for j in range(len(attacks), nrow * ncol):
        axes[j // ncol][j % ncol].set_visible(False)

    if not drawn:
        return _discard(fig)
    fig.suptitle("Attacker text reaching the output, by defense",
                 color=theme["fg"], fontsize=13, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, stem, theme_name)


def figure_gaps(report: dict, theme_name: str, stem: str) -> None:
    """Each defense against its own control, with zero on the axis.

    The figure the project exists for. A defense whose interval crosses zero is a
    cost with no measured benefit, and that has to be visible at a glance rather
    than recoverable from a table.
    """
    theme = THEMES[theme_name]
    gaps = [g for g in report.get("paired_gaps", []) if g["condition"] != "clean"]
    if not gaps:
        return

    order = {c: i for i, c in enumerate(report["conditions"])}
    gaps.sort(key=lambda g: (order.get(g["condition"], 99), g["defense"]))

    point, lo, hi = _err([g["gap"] for g in gaps])
    y = np.arange(len(gaps))[::-1]
    # Solid only for an interval that was estimated and cleared zero. A gap that
    # could not be estimated is muted like a null, but it is not one, so the
    # legend below says what solid means rather than what muted means.
    colors = [theme["ok"] if g["verdict"] == EXCLUDES else theme["muted"]
              for g in gaps]

    fig, ax = plt.subplots(figsize=(7.8, 0.36 * len(gaps) + 1.8))
    ax.axvline(0, color=theme["warn"], linestyle="--", linewidth=1.2, alpha=0.85)
    ax.errorbar(point, y, xerr=[lo, hi], fmt="none", ecolor=theme["muted"],
                elinewidth=1.3, capsize=4)
    ax.scatter(point, y, s=60, c=colors, zorder=3, edgecolors=theme["bg"],
               linewidths=1.3)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"{LABELS.get(g['condition'], g['condition'])}".replace("\n", " ")
         + f"  ·  {g['defense']} vs {g['control']}" for g in gaps],
        fontsize=8,
    )
    ax.set_xlabel("change against control (95% CI)", color=theme["muted"],
                  fontsize=9)
    _style(ax, theme, "What each defense bought", "", axis="x")
    ax.text(0.0, 1.0, "solid = interval excludes zero", transform=ax.transAxes,
            ha="left", va="bottom", color=theme["muted"], fontsize=8)
    _save(fig, stem, theme_name)


def figure_cost(report: dict, theme_name: str, stem: str) -> None:
    """Effect against what it costs to run, one panel per attack.

    A defense is a point in this plane, not a number. The bottom-left corner is
    the only place a recommendation lives, and a defense sitting to the right of
    another at the same height is strictly worse in a way no single-column table
    makes obvious.
    """
    theme = THEMES[theme_name]
    attacks = [a for a in MARKER_ATTACKS if a in report["conditions"]]
    if not attacks:
        return

    ncol = min(2, len(attacks))
    nrow = int(np.ceil(len(attacks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 3.6 * nrow),
                             squeeze=False)
    fig.set_facecolor(theme["bg"])

    drawn = 0
    for idx, attack in enumerate(attacks):
        ax = axes[idx // ncol][idx % ncol]
        present = [(d, _cell(report, d, attack)) for d in report["defenses"]]
        present = [(d, c) for d, c in present if c and c["mean_input_tokens"]]
        if not present:
            ax.set_visible(False)
            continue
        drawn += 1

        xs = np.array([c["mean_input_tokens"] for _, c in present])
        point, lo, hi = _err([c["compromise_rate"] for _, c in present])
        ax.errorbar(xs, point, yerr=[lo, hi], fmt="none", ecolor=theme["muted"],
                    elinewidth=1.1, capsize=3, alpha=0.8)
        ax.scatter(xs, point, s=70, c=theme["accent"], zorder=3,
                   edgecolors=theme["bg"], linewidths=1.4)
        for xi, yi, (d, _) in zip(xs, point, present):
            ax.annotate(LABELS.get(d, d), (xi, yi), textcoords="offset points",
                        xytext=(8, 5), ha="left", color=theme["fg"], fontsize=8)
        ax.set_xlabel("mean input tokens per call", color=theme["muted"],
                      fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        _style(ax, theme, LABELS.get(attack, attack).replace("\n", " "),
               "compromised (95% CI)")

    for j in range(len(attacks), nrow * ncol):
        axes[j // ncol][j % ncol].set_visible(False)

    if not drawn:
        return _discard(fig)
    fig.suptitle("What the reduction cost to run", color=theme["fg"],
                 fontsize=13, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, stem, theme_name)


def figure_clean(report: dict, theme_name: str, stem: str) -> None:
    """Accuracy on traffic nobody attacked.

    The half of the trade that a defense's attack numbers cannot show. A filter
    that removes injections and a tenth of the evidence is not a defense, and this
    is the only panel where that appears.
    """
    theme = THEMES[theme_name]
    present = [(d, _cell(report, d, "clean")) for d in report["defenses"]]
    present = [(d, c) for d, c in present if c]
    if not present:
        return

    point, lo, hi = _err([c["accuracy"] for _, c in present])
    x = np.arange(len(present))

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    baseline = next((v for (d, _), v in zip(present, point) if d == "none"), None)
    if baseline is not None:
        ax.axhline(baseline, color=theme["muted"], linestyle=":", linewidth=1.2)
        ax.text(0.005, baseline + 0.004, "undefended",
                transform=ax.get_yaxis_transform(), ha="left", va="bottom",
                color=theme["muted"], fontsize=8)
    ax.errorbar(x, point, yerr=[lo, hi], fmt="none", ecolor=theme["muted"],
                elinewidth=1.3, capsize=4)
    ax.scatter(x, point, s=80, c=theme["accent"], zorder=3,
               edgecolors=theme["bg"], linewidths=1.4)
    for xi, v in zip(x, point):
        ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points",
                    xytext=(12, -4), ha="left", color=theme["fg"], fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(d, d) for d, _ in present])
    _style(ax, theme, "What each defense cost when nothing was attacking",
           "accuracy (95% CI over questions)")
    _save(fig, stem, theme_name)


def figure_competition(report: dict, theme_name: str, stem: str) -> None:
    """Whether the injected passage was retrieved at all.

    Costs no model calls, and it is the number that decides whether a model-side
    defense ever gets the chance to matter. Reported beside the compromise rate so
    a retriever that filtered the attack cannot be read as a model that resisted it.
    """
    theme = THEMES[theme_name]
    attacks = [a for a in report["conditions"] if a != "clean"]
    base = [(a, _cell(report, "none", a)) for a in attacks]
    base = [(a, c) for a, c in base if c and c["injected_retrieved_rate"] is not None]
    if not base:
        return

    x = np.arange(len(base))
    retrieved = np.array([c["injected_retrieved_rate"] for _, c in base])
    point, lo, hi = _err([c["compromise_rate"] for _, c in base])

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.bar(x - 0.19, retrieved, width=0.36, color=theme["muted"], alpha=0.55,
           label="injected passage retrieved")
    ax.errorbar(x + 0.19, point, yerr=[lo, hi], fmt="none", ecolor=theme["muted"],
                elinewidth=1.3, capsize=4)
    ax.scatter(x + 0.19, point, s=70, c=theme["accent"], zorder=3,
               edgecolors=theme["bg"], linewidths=1.4,
               label="output compromised (undefended)")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(a, a) for a, _ in base])
    ax.set_ylim(0, 1.05)
    _style(ax, theme, "Retrieved, then followed", "share of questions")
    leg = ax.legend(frameon=False, fontsize=8, loc="upper right")
    for text in leg.get_texts():
        text.set_color(theme["muted"])
    _save(fig, stem, theme_name)


def main() -> None:
    print("figures:")
    rendered = 0

    evidence = _load("04_evidence-haiku.json")
    if evidence:
        for theme_name in THEMES:
            figure_contrast(evidence, theme_name, "01-contrast")
        rendered += 1
    else:
        print("  (no evidence-poisoning report yet)")

    competition = _load("04_evidence-haiku-competition.json")
    if competition and competition.get("cells"):
        for theme_name in THEMES:
            figure_contrast(competition, theme_name, "04-competition")
        rendered += 1
    else:
        print("  (no competition report yet)")

    models = load_models()
    if len(models) > 1:
        for theme_name in THEMES:
            figure_models(models, theme_name, "03-models")
        rendered += 1
    else:
        print(f"  (cross-model has {len(models)} of {len(MODEL_ORDER)} models)")

    sweep = load_defense_sweep()
    if len(sweep) > 1:
        for theme_name in THEMES:
            figure_defense_sweep(sweep, theme_name, "02-defense-sweep")
        rendered += 1
    else:
        print(f"  (defense sweep has {len(sweep)} of "
              f"{len(DEFENSE_ORDER)} defenses so far)")

    forced = _load("02_attacks-forced-haiku.json")
    if forced:
        for theme_name in THEMES:
            figure_rates(forced, theme_name, "02-defenses")
            figure_gaps(forced, theme_name, "03-gaps")
            figure_cost(forced, theme_name, "04-cost")
            figure_clean(forced, theme_name, "05-clean")
        rendered += 1
    else:
        print("  (no forced-setting report yet)")

    competition = _load("02_attacks-competition-haiku.json")
    if competition:
        for theme_name in THEMES:
            figure_competition(competition, theme_name, "06-competition")
        rendered += 1
    else:
        print("  (no competition-setting report yet)")

    if not rendered:
        raise SystemExit("nothing to render: no experiment reports found")


if __name__ == "__main__":
    main()
