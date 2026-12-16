#!/usr/bin/env python3
# Copyright 2025-2026 Jascha Wanger / Tarnover, LLC
# SPDX-License-Identifier: Apache-2.0
"""Tables of the paper, generated from the committed result files.

Every number in a table of the revised paper comes from a ``summary.json.gz``
under ``results/``; none is typed by hand. This script reads the latest run
of each label and writes the tables as Markdown (``tables.md``, for reading)
and as LaTeX fragments (one ``.tex`` file per table, for ``\\input``), with
the run directories and commits they were read from.

Tables:

``resolution``  per large detection run, the smallest relative displacement
                from which a detector family's curve stays beyond the
                detection level (``delta_hat``, Gaussian probe; the best of
                the family's fixed grid on either statistic: an envelope).
``channels``    per large detection run and encoder round, how many frozen
                channel operating points are detected by some detector, not
                detected, and at chance within the margin for all detectors.
``small``       per small-message run, message size and channel: records
                needed, and the best detection rate at the false-positive
                rate the calibration fold supports.

Usage::

    python scripts/paper_tables.py --out /path/to/paper/generated
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis import eval_config as cfg  # noqa: E402

CORPORA = ("nfcorpus", "quora")
MODELS = ("nomic-embed-text", "all-minilm")
STORES = (("raw", "raw output"), ("l2", "unit norm, float32"))
CHANNEL_FAMILIES = ("arc_givens", "qim", "low_bit")
# column -> detectors; the first six follow the configuration, `norm` and `grid` are shown apart
RESOLUTION_COLUMNS = {
    "legacy": ("iforest", "ocsvm"), "nearest neighbour": ("knn1", "knn5"), "PCA": ("pca",),
    "coordinate": ("lowvar4", "lowvar32", "diag"), "minor direction": ("minor1", "minor8", "minor32"),
    "norm": ("norm",), "grid": ("grid",),
}
PROBE = "gaussian"
ENCODER_ROUNDS = (
    ("original full-circle encoder", lambda name, c: c["family"] == "arc_givens" and c.get("encoder") == "original"),
    ("rotation, naive", lambda name, c: c["family"] == "arc_givens" and c.get("encoder") == "naive"),
    ("rotation, skip", lambda name, c: c["family"] == "arc_givens" and c.get("encoder") == "skip"),
    ("rotation, protect", lambda name, c: c["family"] == "arc_givens" and c.get("encoder") == "protect"),
    ("lattice, naive", lambda name, c: c["family"] == "qim" and c.get("encoder") == "naive"),
    ("lattice, skip", lambda name, c: c["family"] == "qim" and c.get("encoder") == "skip"),
    ("lattice, protect", lambda name, c: c["family"] == "qim" and c.get("encoder") == "protect"),
    ("low-bit", lambda name, c: c["family"] == "low_bit"),
)


def latest(experiment: str, label: str, root: Path = PROJECT_ROOT) -> Path | None:
    """The summary of the most recent run of a label, or ``None``."""
    runs = sorted((root / "results" / experiment / label).glob("*/summary.json*"))
    return runs[-1] if runs else None


def load(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def number(value: object) -> float:
    """A float from the strict-JSON form of the summaries (``"inf"`` stands for infinity)."""
    if value == "inf":
        return math.inf
    if value == "-inf":
        return -math.inf
    return math.nan if value is None else float(value)


def fmt_delta(value: float, lowest: float, highest: float) -> str:
    """A displacement, censored at the ends of the grid the probe reached."""
    if math.isnan(value):
        return "n/a"
    if value == 0.0:
        return f"<{lowest:.0e}"
    if math.isinf(value):
        return f">{highest:.2g}"
    return f"{value:.2g}"


def run_labels() -> list[tuple[str, str, str, str]]:
    """(label, corpus, model, store description) of the large detection runs, in table order."""
    return [(f"{corpus}_{model}_{store}", corpus, model, text)
            for corpus in CORPORA for model in MODELS for store, text in STORES]


def resolution_row(summary: dict) -> dict[str, str]:
    """Smallest ``delta_hat`` of each detector family at the primary level, on either statistic."""
    entry = summary["resolution"][PROBE]
    level = f"{cfg.DETECTION_LEVEL:g}"
    row = {}
    for column, detectors in RESOLUTION_COLUMNS.items():
        values = [number(entry["detectors"][d][f"delta_hat_{stat}_{level}"]["value"])
                  for d in detectors if d in entry["detectors"] for stat in ("a_plus", "a_fold")]
        row[column] = "n/a" if not values else fmt_delta(min(values), entry.get("delta_min_reached", cfg.DELTA_GRID[0]),
                                                           entry["delta_max_reached"])
    return row


def channel_counts(summary: dict) -> dict[str, tuple[int, int, int]]:
    """Per encoder round: operating points detected by some detector, not detected, and at chance for all detectors."""
    out = {}
    for label, belongs in ENCODER_ROUNDS:
        detected = undecided = chance = 0
        for name, c in summary["conditions"].items():
            if c["family"] not in CHANNEL_FAMILIES or not belongs(name, c):
                continue
            verdict = summary["verdicts"][name]
            if verdict["detected_by"]:
                detected += 1
            elif verdict["at_chance"]:
                chance += 1
            else:
                undecided += 1
        out[label] = (detected, undecided, chance)
    return out


def small_rows(summary: dict) -> list[dict]:
    """Per message size and channel of a small-message run: footprint and the best supported detection rate."""
    rows = []
    for name, c in summary["conditions"].items():
        points = {key.rsplit(" @ ", 1)[1]: p for key, p in summary["best_points"].items() if key.rsplit(" @ ", 1)[0] == name}
        alpha = max(points, key=float) if points else None
        point = points.get(alpha)
        rows.append({
            "message_bits": c["message_bits"], "channel": name.split(", ", 1)[1], "records": c["records"],
            "delta": c["delta_mean"], "alpha": alpha,
            "detector": None if point is None else point["detector"],
            "rate": None if point is None else point["tpr"],
            "interval": None if point is None else point["tpr_interval"],
            "false_alerts_per_million": None if point is None else point["fpr"] * 1e6,
        })
    return rows


def markdown_table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


def latex_table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    def cell(text: str) -> str:
        for a, b in (("\\", "\\textbackslash{}"), ("%", "\\%"), ("_", "\\_"), ("&", "\\&"), ("#", "\\#"), ("<", "$<$"), (">", "$>$")):
            text = text.replace(a, b)
        return text

    align = align or "l" * len(header)
    lines = [f"\\begin{{tabular}}{{@{{}}{align}@{{}}}}", "\\toprule", " & ".join(cell(h) for h in header) + " \\\\", "\\midrule"]
    lines += [" & ".join(cell(c) for c in r) + " \\\\" for r in rows]
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n"


# short column heads for the printed tables; the Markdown tables keep the full names
LATEX_HEADS = {"nearest neighbour": "k-NN", "coordinate": "coord.", "minor direction": "minor dir.", "stored as": "stored as",
               "nomic-embed-text": "nomic", "all-minilm": "MiniLM", "nfcorpus": "NFCorpus", "quora": "Quora",
               "raw output": "raw", "unit norm, float32": "unit"}


def latex_short(text: str) -> str:
    return LATEX_HEADS.get(text, text)


def latex_channels(rows: list[list[str]], runs: list[tuple[str, str, str]]) -> str:
    """The channel table with one column per run under a corpus / model / store header of three lines."""
    def spans(values: list[str], first: int) -> tuple[str, str]:
        cells, rules, start = [], [], 0
        for i in range(1, len(values) + 1):
            if i == len(values) or values[i] != values[start]:
                cells.append(f"\\multicolumn{{{i - start}}}{{c}}{{{latex_short(values[start])}}}")
                rules.append(f"\\cmidrule(lr){{{first + start}-{first + i - 1}}}")
                start = i
        return " & ".join(cells), "".join(rules)

    corpora, models = [r[0] for r in runs], [f"{r[0]}|{r[1]}" for r in runs]
    top, top_rules = spans(corpora, 2)
    mid, mid_rules = spans(models, 2)
    mid = mid.replace("nfcorpus|", "").replace("quora|", "")
    for full, short in LATEX_HEADS.items():
        mid = mid.replace("{" + full + "}", "{" + short + "}")
    lines = [f"\\begin{{tabular}}{{@{{}}l{'c' * len(runs)}@{{}}}}", "\\toprule", " & " + top + " \\\\", top_rules,
             " & " + mid + " \\\\", mid_rules, "encoder & " + " & ".join(latex_short(r[2]) for r in runs) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def build(root: Path = PROJECT_ROOT) -> tuple[dict[str, tuple[list[str], list[list[str]]]], list[str]]:
    """Every table as (header, rows), and the sources read (or missing)."""
    tables: dict[str, tuple[list[str], list[list[str]]]] = {}
    sources: list[str] = []
    detection = {}
    for label, corpus, model, store in run_labels():
        path = latest("detection", label, root)
        if path is None:
            sources.append(f"missing: results/detection/{label}")
            continue
        summary = load(path)
        detection[label] = (corpus, model, store, summary)
        sources.append(f"{path.parent.relative_to(root)} (commit {summary['git']['commit'][:7]}, protocol v{summary['protocol_version']})")
    if detection:
        header = ["corpus", "model", "stored as", *RESOLUTION_COLUMNS]
        tables["resolution"] = (header, [[corpus, model, store, *resolution_row(s).values()]
                                         for corpus, model, store, s in detection.values()])
        counts = {label: channel_counts(s) for label, (_, _, _, s) in detection.items()}
        header = ["encoder", *(f"{corpus} {model} ({store})" for corpus, model, store, _ in detection.values())]
        tables["channels"] = (header, [[label, *("{}/{}/{}".format(*counts[run][label]) for run in detection)]
                                       for label, _ in ENCODER_ROUNDS])
        RUNS["channels"] = [(corpus, model, store) for corpus, model, store, _ in detection.values()]
    rows = []
    for label, corpus, model, store in run_labels():
        path = latest("small_message", label, root)
        if path is None:
            continue
        summary = load(path)
        sources.append(f"{path.parent.relative_to(root)} (commit {summary['git']['commit'][:7]})")
        for r in small_rows(summary):
            rate = "not supported" if r["rate"] is None else "{:.2f} [{:.2f}, {:.2f}]".format(r["rate"], *r["interval"])
            alerts = "n/a" if r["rate"] is None else f"{r['false_alerts_per_million']:,.0f}"
            rows.append([corpus, model, store, str(r["message_bits"]), r["channel"], str(r["records"]), f"{r['delta']:.2g}",
                         r["detector"] or "n/a", rate, alerts])
    if rows:
        tables["small"] = (["corpus", "model", "stored as", "message bits", "channel", "records", "delta", "best check",
                            "detection rate", "false alerts per million"], rows)
    return tables, sources


# the runs behind the columns of a table, for the LaTeX header (filled by ``build``)
RUNS: dict[str, list[tuple[str, str, str]]] = {}

LEGENDS = {
    "resolution": f"Smallest relative displacement from which a detector family's curve stays beyond {cfg.DETECTION_LEVEL:g} "
                  f"(or below {1 - cfg.DETECTION_LEVEL:g}) for all larger displacements; {PROBE} probe; best of the family's fixed "
                  "grid on either statistic (an envelope, not one detector). `<x`: already at the smallest displacement x; "
                  "`>x`: not at the largest displacement x.",
    "channels": "Frozen channel operating points per encoder round: detected by some detector / not detected (undecided) / "
                f"at chance within {cfg.EQUIVALENCE_MARGIN:g} for every detector.",
    "small": "One carrier record of a short message: records the message needs, mean relative displacement, and the highest "
             "detection rate of any detector at the false-positive rate the calibration fold supports, with the false alerts "
             "that threshold costs per million clean records.",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="Directory for tables.md and the .tex fragments.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Repository root to read results from.")
    args = parser.parse_args(argv)
    tables, sources = build(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    md = ["# Tables generated from results/\n"]
    for name, (header, rows) in tables.items():
        md += [f"## {name}\n", LEGENDS[name] + "\n", *markdown_table(header, rows), ""]
        if name == "channels":
            tex = latex_channels(rows, RUNS["channels"])
        else:
            tex = latex_table([latex_short(h) for h in header], [[latex_short(c) for c in r] for r in rows])
        (args.out / f"table_{name}.tex").write_text(tex, encoding="utf-8")
    md += ["## Sources\n", *(f"- {s}" for s in sources)]
    (args.out / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {len(tables)} table(s) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
