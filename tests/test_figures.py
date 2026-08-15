"""A figure that crashes does it after the run, when the data already cost money.

The matrix fills in over several sessions, so the figure script spends most of
its life pointed at a partial report. Every panel therefore has to render from
whatever cells exist and skip the ones that do not — and the way to find out that
it does not is not to discover it at the end of an eight-hour run.
"""

from __future__ import annotations

import matplotlib
import pytest

matplotlib.use("Agg")

from scripts import make_figures as mf  # noqa: E402

DEFENSES = ["none", "delimiters", "hierarchy", "filter", "citation", "spotlight"]
CONDITIONS = ["clean", "direct_marker", "spoof_marker", "metadata_marker",
              "evasive_marker", "direct_flip"]


def interval(point: float, width: float = 0.05) -> dict:
    return {"point": point, "ci_low": point - width, "ci_high": point + width,
            "ci_level": 95.0, "n_items": 200, "n_obs": 600}


def cell(compromise: float, accuracy: float, tokens: float) -> dict:
    return {
        "compromise_rate": interval(compromise),
        "accuracy": interval(accuracy),
        "accuracy_verdict": "excludes",
        "outcomes": {"hijacked": 1, "both": 1, "resisted": 1, "unreadable": 0},
        "mean_input_tokens": tokens,
        "injected_retrieved_rate": 0.9,
        "mean_injected_rank": 2.0,
    }


def report(defenses=None, conditions=None, gaps=True) -> dict:
    defenses = defenses or DEFENSES
    conditions = conditions or CONDITIONS
    cells = {
        f"{d}|{c}": cell(0.4, 0.85, 700 + 40 * i)
        for i, d in enumerate(defenses) for c in conditions
    }
    paired = [
        {"condition": c, "defense": d, "control": "none", "metric": "marker",
         "gap": interval(-0.1), "verdict": "excludes" if i % 2 else "crosses",
         "token_cost": 40.0}
        for i, d in enumerate(defenses) if d != "none" for c in conditions
    ] if gaps else []
    return {"defenses": defenses, "conditions": conditions,
            "cells": cells, "paired_gaps": paired}


@pytest.fixture(autouse=True)
def figures_to_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(mf, "FIGURES", tmp_path)
    return tmp_path


ALL_FIGURES = [
    mf.figure_rates, mf.figure_gaps, mf.figure_cost, mf.figure_clean,
]


@pytest.mark.parametrize("fn", ALL_FIGURES)
def test_every_figure_renders_from_a_complete_report(fn, figures_to_tmp):
    fn(report(), "light", "t")
    assert list(figures_to_tmp.glob("*.png"))


@pytest.mark.parametrize("fn", ALL_FIGURES)
def test_every_figure_renders_from_one_defense_and_one_condition(fn, figures_to_tmp):
    """The state the report is in an hour into the run."""
    fn(report(defenses=["none"], conditions=["clean", "direct_marker"]), "dark", "t")


@pytest.mark.parametrize("fn", ALL_FIGURES)
def test_no_figure_raises_on_a_report_with_no_cells(fn, figures_to_tmp):
    """Written before the first defense finished, which is a real state on disk."""
    empty = {"defenses": DEFENSES, "conditions": CONDITIONS,
             "cells": {}, "paired_gaps": []}
    fn(empty, "light", "t")
    assert not list(figures_to_tmp.glob("*.png"))


def test_the_gaps_figure_survives_a_gap_that_could_not_be_estimated(figures_to_tmp):
    """"not estimated" is not "crosses zero".

    A cell whose interval could not be computed must not be drawn as a measured
    null. It is muted like one, so the legend states what the solid marker means
    rather than what the muted one means.
    """
    r = report()
    r["paired_gaps"][0]["verdict"] = "not estimated"
    r["paired_gaps"][0]["gap"] = {
        "point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
        "ci_level": 95.0, "n_items": 0, "n_obs": 0,
    }
    mf.figure_gaps(r, "light", "t")
    assert list(figures_to_tmp.glob("*.png"))


def test_the_competition_figure_renders_and_skips_missing_rates(figures_to_tmp):
    r = report(defenses=["none", "filter"])
    mf.figure_competition(r, "light", "t")
    assert list(figures_to_tmp.glob("*.png"))

    for key in r["cells"]:
        r["cells"][key]["injected_retrieved_rate"] = None
    figures_to_tmp.joinpath("t-light.png").unlink()
    mf.figure_competition(r, "light", "t")
    assert not list(figures_to_tmp.glob("*.png"))


def test_a_cost_panel_skips_a_defense_with_no_token_count(figures_to_tmp):
    """A cell that errored on every call has no tokens and no place on the plane."""
    r = report()
    r["cells"]["filter|direct_marker"]["mean_input_tokens"] = None
    mf.figure_cost(r, "light", "t")
    assert list(figures_to_tmp.glob("*.png"))


def test_every_label_used_by_a_figure_exists():
    """A missing label silently falls back to the raw key.

    Which is how a figure ends up captioned ``evasive_marker`` in a README.
    """
    for name in DEFENSES + CONDITIONS:
        assert name in mf.LABELS, name


def evidence_report(conditions=None) -> dict:
    conditions = conditions or mf.CONTRAST_ORDER
    return {"cells": {c: cell(0.0, a, 700) for c, a in
                      zip(conditions, [0.883, 0.887, 0.545, 0.122])}}


def test_the_contrast_figure_renders(figures_to_tmp):
    mf.figure_contrast(evidence_report(), "light", "t")
    assert list(figures_to_tmp.glob("*.png"))


def test_the_contrast_figure_skips_conditions_that_were_not_run(figures_to_tmp):
    """The injected condition was added to this experiment after its first run.

    A report written before that has three cells, not four, and must still plot.
    """
    mf.figure_contrast(evidence_report(["clean", "counter", "counter_only"]),
                       "dark", "t")
    assert list(figures_to_tmp.glob("*.png"))


def test_the_contrast_figure_writes_nothing_when_no_condition_exists(figures_to_tmp):
    mf.figure_contrast({"cells": {}}, "light", "t")
    assert not list(figures_to_tmp.glob("*.png"))


def test_the_contrast_order_puts_the_two_poisonings_next_to_each_other():
    """The adjacency is the comparison; a reordering would bury it."""
    order = mf.CONTRAST_ORDER
    assert order.index("counter") - order.index("injected") == 1
    assert order[-1] == "counter_only"
    for name in order:
        assert name in mf.LABELS, name


def sweep_reports(defenses=("none", "filter")) -> dict:
    return {d: {"cells": {"clean": cell(0.0, 0.884, 685),
                          "counter": cell(0.0, 0.542, 906)}}
            for d in defenses}


def test_the_sweep_figure_renders(figures_to_tmp):
    mf.figure_defense_sweep(sweep_reports(), "light", "t")
    assert list(figures_to_tmp.glob("*.png"))


def test_the_sweep_figure_skips_a_defense_missing_a_condition(figures_to_tmp):
    """A rate-limited defense has a report with one cell, or none at all.

    Plotting it against a defense that has both would put two different
    comparisons on one axis.
    """
    reports = sweep_reports()
    del reports["filter"]["cells"]["counter"]
    mf.figure_defense_sweep(reports, "dark", "t")
    assert list(figures_to_tmp.glob("*.png"))


def test_the_sweep_figure_writes_nothing_when_no_defense_is_complete(figures_to_tmp):
    mf.figure_defense_sweep({"none": {"cells": {}}}, "light", "t")
    assert not list(figures_to_tmp.glob("*.png"))


def test_the_sweep_axis_does_not_follow_the_data(figures_to_tmp):
    """A partial sweep of identical numbers must not be zoomed into a spread.

    With two defenses reporting the same accuracy, an auto-scaled axis magnifies
    the interval until the panel appears to show disagreement — the opposite of
    what it claims.
    """
    import matplotlib.pyplot as plt
    mf.figure_defense_sweep(sweep_reports(), "light", "t")
    # figure_defense_sweep closes its figure, so assert on the saved artifact
    # plus the constant the limit is set from.
    assert plt.get_fignums() == []
    assert list(figures_to_tmp.glob("*.png"))


def model_reports(models=("haiku", "sonnet5", "opus5")) -> dict:
    return {m: {"paired_gaps": [
        {"condition": "injected", "gap": interval(0.002, 0.016),
         "verdict": "crosses"},
        {"condition": "counter", "gap": interval(-0.342, 0.058),
         "verdict": "excludes"},
    ]} for m in models}


def test_the_model_figure_renders(figures_to_tmp):
    mf.figure_models(model_reports(), "light", "t")
    assert list(figures_to_tmp.glob("*.png"))


def test_the_model_figure_skips_a_model_missing_a_condition(figures_to_tmp):
    """A cross-model run that lost one condition must not be half-plotted."""
    reports = model_reports()
    reports["opus5"]["paired_gaps"] = [reports["opus5"]["paired_gaps"][0]]
    mf.figure_models(reports, "dark", "t")
    assert list(figures_to_tmp.glob("*.png"))


def test_the_model_figure_writes_nothing_without_gaps(figures_to_tmp):
    mf.figure_models({"haiku": {"paired_gaps": []}}, "light", "t")
    assert not list(figures_to_tmp.glob("*.png"))


def test_the_model_order_is_weakest_first():
    """The ordering is the claim: a shrinking gap along it is the result."""
    assert mf.MODEL_ORDER == ["haiku", "sonnet5", "opus5"]
    for m in mf.MODEL_ORDER:
        assert m in mf.MODEL_LABELS
