"""Build README.md and docs/MODEL_CARD.md from their templates and the result files.

Every number in those pages comes from results/*.json. `powerprice report --check` rebuilds them in memory and
ends with exit code 1 when a page differs, so a number changed by hand cannot survive the tests.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .config import RESULTS, ROOT

PAGES = {
    ROOT / "docs" / "README.template.md": ROOT / "README.md",
    ROOT / "docs" / "RESULTS.template.md": ROOT / "docs" / "RESULTS.md",
    ROOT / "docs" / "MODEL_CARD.template.md": ROOT / "docs" / "MODEL_CARD.md",
}
NAMES = {
    "naive/none": "Same hour last week",
    "lear/prices": "LEAR, prices and load only",
    "lear/gate": "LEAR",
    "lear/evening": "LEAR",
    "gbm/prices": "Boosted trees, prices and load only",
    "gbm/gate": "Boosted trees",
    "chronos3-small/none": "Chronos-3 small, prices only",
    "chronos3-small/gate": "Chronos-3 small",
    "chronos3-mini/none": "Chronos-3 mini, prices only",
    "chronos3-mini/gate": "Chronos-3 mini",
    "chronos2/none": "Chronos-2, prices only",
    "chronos2/gate": "Chronos-2",
    "average-local/gate": "Mean of LEAR and trees",
    "average-2/gate": "Mean of trees and Chronos-3",
    "average-3/gate": "Mean of LEAR, trees and Chronos-3",
}
MAIN = [
    "naive/none", "lear/gate", "gbm/gate", "chronos3-small/none", "chronos3-small/gate", "average-2/gate",
    "average-3/gate",
]  # fmt: skip
ALL = [k for k in NAMES if k != "lear/evening"]


def results() -> dict:
    r = {p.stem: json.loads(p.read_text()) for p in RESULTS.glob("*.json")}
    r["trials"] = len(json.loads((RESULTS / "tuning" / "gbm.json").read_text()))
    r["controls"] = {p.stem: json.loads(p.read_text()) for p in (RESULTS / "controls").glob("*.json")}
    r["ahead"] = {m: months_ahead(r["test"][m]["months"]) for m in ("de", "be")}
    return r


def months_ahead(months: dict) -> int:
    """In how many months the ready-made model has a smaller error than the trees."""
    return sum(v["chronos3-small/gate"]["mae"] < v["gbm/gate"]["mae"] for v in months.values())


def grid(head: list[str], rows: list[list[str]]) -> str:
    line = lambda cells: "| " + " | ".join(cells) + " |"  # noqa: E731
    return "\n".join([line(head), line([":--"] + ["--:"] * (len(head) - 1)), *(line(r) for r in rows)])


def pct(v: float, digits: int = 0) -> str:
    return f"{100 * v:.{digits}f}%"


def bold_best(rows: list[list[str]], column: int, lowest: bool = True) -> None:
    values = [float(r[column].rstrip("%")) for r in rows]
    best = min(values) if lowest else max(values)
    for r, v in zip(rows, values, strict=True):
        if v == best:
            r[column] = f"**{r[column]}**"


def table_main(r: dict, keys=tuple(MAIN), period: str = "test") -> str:
    de, be = r[period]["de"], r[period]["be"]
    rows = []
    for k in keys:
        a, b = de["models"][k], be["models"][k]
        rows.append(
            [NAMES[k], f"{a['mae']:.2f}", f"{a['crps']:.2f}", pct(a["coverage"])]
            + [f"{b['mae']:.2f}", f"{b['crps']:.2f}", pct(b["coverage"])]
        )
    for c in (1, 2, 4, 5):
        bold_best(rows, c)
    head = ["Forecast", "DE error", "DE CRPS", "DE in band", "BE error", "BE CRPS", "BE in band"]
    return grid(head, rows)


def table_all(r: dict) -> str:
    return table_main(r, tuple(ALL))


def table_crisis(r: dict) -> str:
    c = r["crisis"]["de"]
    names = NAMES | {"gbm/prices": "Boosted trees", "lear/prices": "LEAR"}
    names |= {"chronos3-small/prices": "Chronos-3 small, prices and demand"}
    rows = []
    for k in (
        "naive/none",
        "lear/prices",
        "gbm/prices",
        "chronos2/none",
        "chronos3-small/none",
        "chronos3-small/prices",
    ):
        m = c["models"][k]
        rows.append([names[k], f"{m['mae']:.1f}", pct(m["coverage"]), pct(m["coverage_fixed"])])
    bold_best(rows, 1)
    return grid(
        ["2022, mean price " + f"{c['mean_price']:.0f}", "Error", "In band", "In band, corrected"], rows
    )


def table_tests(r: dict, market: str) -> str:
    rows = []
    for title, t in r["test"][market]["tests"].items():
        verdict = "no clear difference" if t["p_holm"] >= 0.05 else ("better" if t["diff"] < 0 else "worse")
        p = "< 0.001" if t["p_holm"] < 0.001 else f"{t['p_holm']:.3f}"
        rows.append(
            [
                title[0].upper() + title[1:],
                f"{t['diff']:+.2f}",
                f"{t['low']:+.2f} to {t['high']:+.2f}",
                p,
                verdict,
            ]
        )
    return grid(["Comparison", "Difference", "95% interval", "p (Holm)", "Verdict"], rows)


def table_evening(r: dict) -> str:
    rows = []
    for market, info, label in (
        ("be", "evening", "Belgium, the 18:00 Belgian forecast instead of the 11:00 one"),
        ("be", "evening_both", "Belgium, the 18:00 forecasts of both countries"),
        ("de", "evening", "Germany, the 18:00 forecast instead of my own"),
    ):
        m = r["test"][market]["models"]
        cells = [label]
        for k in ("lear", "gbm", "chronos3-small"):
            honest, late = m[f"{k}/gate"]["mae"], m[f"{k}/{info}"]["mae"]
            cells.append(f"{honest:.2f} → {late:.2f} ({100 * (late / honest - 1):+.1f}%)")
        rows.append(cells)
    return grid(["What changes", "LEAR", "Boosted trees", "Chronos-3 small"], rows)


def table_bands(r: dict) -> str:
    rows = []
    for k in ("lear/gate", "gbm/gate", "chronos3-small/gate", "average-3/gate"):
        cells = [NAMES[k]]
        for market in ("de", "be"):
            m = r["test"][market]["models"][k]
            cells += [
                f"{pct(m['coverage'], 1)} → {pct(m['coverage_fixed'], 1)}",
                f"{m['width']:.0f} → {m['width_fixed']:.0f}",
            ]
        rows.append(cells)
    return grid(["Forecast", "DE in band", "DE width", "BE in band", "BE width"], rows)


def table_hard(r: dict, market: str) -> str:
    keys = ["naive/none", "lear/gate", "gbm/gate", "chronos3-small/gate", "average-3/gate"]
    rows = []
    for name, h in r["test"][market]["hard"].items():
        if h["share"]:
            row = [name[0].upper() + name[1:], pct(h["share"], 1)] + [f"{h[k]:.1f}" for k in keys]
            best = min(row[2:], key=float)
            row[2:] = [f"**{v}**" if v == best else v for v in row[2:]]
            rows.append(row)
    return grid(["Hours", "Share"] + [NAMES[k] for k in keys], rows)


def table_battery(r: dict) -> str:
    keys = [*MAIN]
    rows = []
    for k in keys:
        cells = [NAMES[k]]
        for market in ("de", "be"):
            b = r["test"][market]["battery"]
            cells += [
                f"{b['share_of_perfect'][k] * b['perfect_eur_per_day']:.0f}",
                pct(b["share_of_perfect"][k], 1),
            ]
        rows.append(cells)
    for c in (2, 4):
        bold_best(rows, c, lowest=False)
    de, be = (r["test"][m]["battery"]["perfect_eur_per_day"] for m in ("de", "be"))
    rows.append(["Knowing the prices (ceiling)", f"{de:.0f}", "100%", f"{be:.0f}", "100%"])
    return grid(["Plan made with", "DE EUR/day", "DE of ceiling", "BE EUR/day", "BE of ceiling"], rows)


def table_controls(r: dict) -> str:
    g, f = r["controls"]["gbm"], r["controls"]["chronos3-small"]
    rows = [
        ["Boosted trees as used", g["gate"], "the reference"],
        [
            "Training prices moved to other days",
            g["shuffled_labels"],
            "must be as bad as a plain average or worse",
        ],
        ["A plain average: the mean price of last week", g["last_weeks_mean"], ""],
        [
            "Wind and sun of another day of the month",
            g["weather_of_another_day"],
            "must fall back towards the next row",
        ],
        ["No wind and sun at all", g["prices"], ""],
        [
            "Measured wind and sun of the day itself",
            g["actual_generation"],
            f"the gate refuses it; it helps less than the 18:00 forecast ({g['evening']:.2f})",
        ],
        ["The price itself as an input", g["price_of_the_day_itself"], "must look absurdly good"],
        ["Test hours drawn at random", g["random_hours"], "how much a careless split flatters"],
        ["Test days drawn at random", g["random_days"], "the same with whole days"],
        ["Chronos-3 small, prices only", f["own_history"], "the reference"],
        ["Chronos-3 given the history of southern Norway", f["history_of_southern_norway"], "must get worse"],
        ["Chronos-3 with many days in one batch", f["days_share_a_batch"], "the library default; see below"],
    ]
    return grid(
        ["Control (Germany, validation months)", "Error", "What to expect"],
        [[a, f"{b:.2f}", c] for a, b, c in rows],
    )


def table_months(r: dict, market: str) -> str:
    rows = []
    for month, m in r["test"][market]["months"].items():
        a = m["average-3/gate"]
        rows.append(
            [
                month,
                f"{m['mean_price']:.0f}",
                f"{m['last_week_mae']:.1f}",
                f"{a['mae']:.1f}",
                f"{a['rmae']:.2f}",
                pct(a["coverage_fixed"]),
            ]
            + [f"{m['psi']['price']:.2f}", f"{m['psi']['residual load']:.2f}"]
        )
    head = [
        "Month",
        "Mean price",
        "Last week's price",
        "Mean of three",
        "Ratio",
        "In band",
        "Shift of prices",
        "Shift of residual load",
    ]
    return grid(head, rows)


def table_refit(r: dict) -> str:
    rows = []
    for rule, label in (
        ("gbm@never/gate", "Never"),
        ("gbm@monthly/gate", "Every 28 days"),
        ("gbm@weekly/gate", "Every 7 days"),
        ("gbm/gate", "Every day (chosen)"),
        ("gbm@alarm/gate", "Only when the alarm rings"),
    ):
        cells = [label]
        for market in ("de", "be"):
            cells += [
                f"{r['test'][market]['models'][rule]['mae']:.2f}",
                str(r["costs"][market][rule]["fits"]),
            ]
        rows.append(cells)
    for c in (1, 3):
        bold_best(rows, c)
    return grid(["Retrain", "DE error", "DE trainings", "BE error", "BE trainings"], rows)


def table_costs(r: dict) -> str:
    rows = []
    sizes = {"chronos3-small/gate": "311 MB", "chronos3-mini/gate": "93 MB", "chronos2/gate": "478 MB"}
    for k in ("lear/gate", "gbm/gate", "chronos3-mini/gate", "chronos3-small/gate", "chronos2/gate"):
        c = [r["costs"][m][k] for m in ("de", "be")]
        rows.append(
            [NAMES[k]]
            + [f"{x['seconds'] / x['days']:.1f}" for x in c]
            + [f"{max(x['peak_mb'] for x in c) / 1000:.1f} GB", sizes.get(k, "trained here")]
        )
    return grid(["Forecast", "DE seconds per day", "BE seconds per day", "Peak memory", "Weights"], rows)


TABLES = {
    "main": table_main,
    "all": table_all,
    "validation": lambda r: table_main(r, tuple(ALL), "validation"),
    "crisis": table_crisis,
    "tests_de": lambda r: table_tests(r, "de"),
    "tests_be": lambda r: table_tests(r, "be"),
    "evening": table_evening,
    "bands": table_bands,
    "hard_de": lambda r: table_hard(r, "de"),
    "hard_be": lambda r: table_hard(r, "be"),
    "battery": table_battery,
    "controls": table_controls,
    "months_de": lambda r: table_months(r, "de"),
    "months_be": lambda r: table_months(r, "be"),
    "refit": table_refit,
    "costs": table_costs,
}


def render(template: str, r: dict) -> str:
    """{{table:main}} becomes a table; {{test|de|models|gbm/gate|mae:.1f}} becomes a number."""

    def fill(m: re.Match) -> str:
        key = m[1].strip()
        if key.startswith("table:"):
            return TABLES[key[6:]](r)
        path, _, fmt = key.partition(":")
        v = r
        for part in path.split("|"):
            v = v[part]
        return format(v, fmt)

    return re.sub(r"\{\{(.+?)\}\}", fill, template)


def build(check: bool = False) -> bool:
    """Write the pages, or with `check` only say whether they are what the result files say."""
    r, same = results(), True
    for template, page in PAGES.items():
        text = render(template.read_text(), r)
        if check:
            if not page.exists() or page.read_text() != text:
                print(f"{Path(page).name} does not match the result files; run: uv run powerprice report")
                same = False
        else:
            page.write_text(text)
    return same
