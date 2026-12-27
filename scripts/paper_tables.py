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
``payload``     per encoder round and model (unit-norm float32 store of the
                first corpus): payload per vector, mean relative
                displacement, and bit errors over bits tested.
``engines``     per engine of the engine run, how many collection
                configurations returned the float32 bits they were given,
                normalised, rounded to half precision, or changed the values
                in another way.
``stores``      the same four outcomes over all engines, with the channel
                operating points that decode without a bit error from what
                was returned, and the collections whose values change again
                when the vectors are read and written back.
``config``      the frozen configuration of ``analysis/eval_config.py``.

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
ENGINE_LABEL = "nfcorpus_nomic"
# what a collection did to the vectors it was given, in the order the classes are tested
STORE_OUTCOMES = (
    ("kept", "returned the float32 bits"),
    ("normalised", "normalised to unit length"),
    ("half", "rounded to half precision"),
    ("other", "codes only, or changed otherwise"),
)
# channel classes of the engine run shown in the ``stores`` table (float32 operating points)
STORE_CHANNELS = (("rotation, float32", "rotation"), ("QIM, float32", "lattice"), ("low-bit, float32", "low-bit"))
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


def span(values: list[float], fmt: str) -> str:
    """One value, or the range of several, in the given format."""
    low, high = format(min(values), fmt), format(max(values), fmt)
    return low if low == high else f"{low}\u2013{high}"


def payload_cells(summary: dict) -> dict[str, list[str]]:
    """Per encoder round: payload bytes per vector, mean relative displacement, bit errors / bits tested."""
    out = {}
    for label, belongs in ENCODER_ROUNDS:
        members = [c for name, c in summary["conditions"].items() if c["family"] in CHANNEL_FAMILIES and belongs(name, c)]
        if not members:
            out[label] = ["n/a", "n/a", "n/a"]
            continue
        errors, bits = sum(c["bit_errors"] for c in members), sum(c["bits_tested"] for c in members)
        out[label] = [span([c["payload_bytes"] for c in members], "d"), span([c["delta_mean"] for c in members], ".2g"),
                      f"{errors} / {bits:.1e}".replace("e+0", "e")]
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


def store_outcome(write: dict) -> str:
    """What a collection did to the vectors written to it: one of the keys of ``STORE_OUTCOMES``.

    The classes are exclusive and tested in order: every vector came back with the float32 bits
    written; vectors off unit norm came back at unit norm (whatever the returned type); values came
    back on the float16 grid; anything else.
    """
    if write["exact_as_float32"] == write["n"]:
        return "kept"
    if write["normalised"]:
        return "normalised"
    if write["narrowed_width"] == "f16" and write["reference_width"] != "f16":
        return "half"
    return "other"


def engine_rows(summary: dict) -> list[list[str]]:
    """Per engine: collection configurations, and how many fall in each outcome class."""
    counts: dict[str, dict[str, int]] = {}
    for r in summary["rows"]:
        counts.setdefault(r["engine"], dict.fromkeys((k for k, _ in STORE_OUTCOMES), 0))[store_outcome(r["write"])] += 1
    rows = [[engine, str(sum(c.values())), *(str(c[k]) for k, _ in STORE_OUTCOMES)] for engine, c in counts.items()]
    total = [sum(c[k] for c in counts.values()) for k, _ in STORE_OUTCOMES]
    return [*rows, ["all engines", str(sum(total)), *map(str, total)]]


def store_rows(summary: dict) -> list[list[str]]:
    """Per outcome class: collections, engines, operating points decoded without a bit error, and re-write changes."""
    rows = []
    for key, text in STORE_OUTCOMES:
        members = [r for r in summary["rows"] if store_outcome(r["write"]) == key]
        cells = []
        for name, _ in STORE_CHANNELS:
            classes = [r["survival"]["write"]["classes"][name] for r in members if name in r["survival"]["write"]["classes"]]
            cells.append("n/a" if not classes else
                         f"{sum(c['without_bit_error'] for c in classes)}/{sum(c['points'] for c in classes)}")
        again = sum(1 for r in members if r["rewrite"]["n"] - r["rewrite"]["exact_as_float32"] > 0)
        rows.append([text, str(len(members)), str(len({r["engine"] for r in members})), *cells, str(again)])
    return rows


def config_rows() -> list[list[str]]:
    """The frozen configuration as (setting, value) rows, read from ``analysis/eval_config.py``."""
    def seq(values: object, sep: str = ", ") -> str:
        return sep.join(f"{v:g}" if isinstance(v, float) else str(v) for v in values)

    grid = cfg.DELTA_GRID
    per_decade = round(1 / math.log10(grid[1] / grid[0]))
    arc = "; ".join(f"{eps:g} rad, {bits} bits, {'float32' if store == 'f32' else 'native type'}" for eps, bits, store in cfg.ARC_POINTS)
    return [
        ["protocol version", str(cfg.PROTOCOL_VERSION)],
        ["split by document: fit / calibration / test", seq(cfg.SPLIT_FRACTIONS, " / ")],
        ["splits and bootstrap replicates per split",
         "; ".join(f"{k}: {v['n_splits']} and {v['n_bootstrap']}" for k, v in cfg.SCALES.items())],
        ["fewest documents for an interval", str(cfg.MIN_UNITS_FOR_INTERVAL)],
        ["cosine threshold that groups single-chunk documents", f"{cfg.CLUSTER_THRESHOLD:g}"],
        ["displacement grid", f"{grid[0]:g} to {grid[-1]:g}, {len(grid)} points, {per_decade} per decade"],
        ["perturbation classes", seq(c.replace("_", " ") for c in cfg.PERTURBATIONS)],
        ["grid point counted as reached from", f"{cfg.REACHED_FRACTION:g} of the target displacement"],
        ["detection level; sensitivity levels", f"{cfg.DETECTION_LEVEL:g}; {seq(cfg.SENSITIVITY_LEVELS)}"],
        ["equivalence margin; error level; permutations", f"{cfg.EQUIVALENCE_MARGIN:g}; {cfg.ALPHA:g}; {cfg.N_PERMUTATIONS}"],
        ["false-positive rates; vectors required per rate", f"{seq(cfg.FPR_LEVELS)}; {cfg.FPR_SUPPORT} divided by the rate"],
        ["pooled detection: batch sizes; level; batches", f"{seq(cfg.POOLED_SIZES)}; {cfg.POOLED_ALPHA:g}; {cfg.POOLED_BATCHES}"],
        ["isolation forest", seq(f"{k}={v}" for k, v in cfg.IFOREST.items())],
        ["one-class SVM", seq(f"{k}={v}" for k, v in cfg.OCSVM.items()) + f"; at most {cfg.SVM_MAX_FIT} fitting vectors"],
        ["nearest-neighbour k", seq(cfg.KNN_K)],
        ["PCA components", f"{cfg.PCA_COMPONENTS}, at most a third of the fitting vectors"],
        ["least-variable coordinates scored", seq(cfg.LOWVAR_Q)],
        ["minor directions scored", f"{seq(cfg.MINOR_Q)}; only with more than {cfg.MINOR_MIN_FIT_PER_DIM} fitting vectors per dimension"],
        ["coordinates the informed encoders leave untouched", str(cfg.SKIP_COORDS)],
        ["directions the protecting encoders keep fixed", str(cfg.PROTECT_DIRECTIONS)],
        ["original encoder: share of coordinate pairs", seq(name for name, _ in cfg.ARC_LEGACY_POINTS)
         + f"; {cfg.ARC_LEGACY_BITS} bits per pair; angle up to {cfg.ARC_LEGACY_EPS:.4f} rad"],
        ["rotation channel: angle, bits per pair, stored as", arc],
        ["lattice channel: step relative to the norm, cosets", "; ".join(f"{step:g}, {m}" for step, m in cfg.QIM_POINTS)],
        ["low-bit channel: mantissa bits replaced", "; ".join(f"{k}: {seq(v)}" for k, v in cfg.LOW_BIT_K.items())],
    ]


def markdown_table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


def latex_table(header: list[str], rows: list[list[str]], align: str | None = None, total_row: bool = False) -> str:
    def cell(text: str) -> str:
        for a, b in (("\\", "\\textbackslash{}"), ("%", "\\%"), ("_", "\\_"), ("&", "\\&"), ("#", "\\#"), ("<", "$<$"), (">", "$>$")):
            text = text.replace(a, b)
        return text

    align = align or "l" * len(header)
    lines = [f"\\begin{{tabular}}{{@{{}}{align}@{{}}}}", "\\toprule", " & ".join(cell(h) for h in header) + " \\\\", "\\midrule"]
    lines += [" & ".join(cell(c) for c in r) + " \\\\" for r in rows]
    if total_row and len(rows) > 1:
        lines.insert(-1, "\\midrule")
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


def latex_payload(rows: list[list[str]], runs: list[tuple[str, str, str]]) -> str:
    """The payload table with one group of three columns per model."""
    groups = " & ".join(f"\\multicolumn{{3}}{{c}}{{{latex_short(model)}, $d={dim}$}}" for model, dim, _ in runs)
    rules = "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(runs)))
    lines = [f"\\begin{{tabular}}{{@{{}}l{'rrr' * len(runs)}@{{}}}}", "\\toprule", " & " + groups + " \\\\", rules,
             "encoder" + " & bytes & displacement & bit errors" * len(runs) + " \\\\", "\\midrule"]
    lines += [" & ".join(c.replace("\u2013", "--") for c in r) + " \\\\" for r in rows]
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
        store = STORES[-1][0]
        shown = [(model, detection[f"{CORPORA[0]}_{model}_{store}"][3]) for model in MODELS if f"{CORPORA[0]}_{model}_{store}" in detection]
        if shown:
            cells = [payload_cells(summary) for _, summary in shown]
            header = ["encoder"] + [f"{model} (d={summary['dim']}): {what}" for model, summary in shown
                                    for what in ("bytes per vector", "displacement", "bit errors")]
            tables["payload"] = (header, [[label, *(v for c in cells for v in c[label])] for label, _ in ENCODER_ROUNDS])
            RUNS["payload"] = [(model, str(summary["dim"]), "") for model, summary in shown]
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
    path = latest("backends", ENGINE_LABEL, root)
    if path is None:
        sources.append(f"missing: results/backends/{ENGINE_LABEL}")
    else:
        summary = load(path)
        sources.append(f"{path.parent.relative_to(root)} (commit {summary['git']['commit'][:7]})")
        tables["engines"] = (["engine", "collections", *(text for _, text in STORE_OUTCOMES)], engine_rows(summary))
        tables["stores"] = (["what the collection did", "collections", "engines", *(text for _, text in STORE_CHANNELS),
                             "changed again on re-write"], store_rows(summary))
    tables["config"] = (["setting", "value"], config_rows())
    sources.append(f"analysis/eval_config.py (protocol v{cfg.PROTOCOL_VERSION})")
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
    "payload": f"Per encoder round, over its frozen operating points, on the {STORES[-1][1]} store of {CORPORA[0]}: payload "
               "per vector in bytes, mean relative displacement, and bit errors over bits tested when the payload is decoded "
               "from the values the store holds (summed over the operating points and splits).",
    "engines": "Collection configurations per engine (each configuration with vectors as the model returns them and at unit "
               "norm), by what the collection returned for the vectors written to it. The classes are exclusive and tested in "
               "this order: every vector came back with the float32 bits written; vectors off unit norm came back at unit "
               "norm; values came back on the float16 grid; anything else.",
    "stores": "The same classes over all engines. Channel columns: float32 operating points decoded without a bit error from "
              "what the collection returned, over operating points run, summed over the collections of the class. Last "
              "column: collections whose returned values differ again after the vectors are read and written back.",
    "config": "The frozen configuration of the evaluation, read from analysis/eval_config.py.",
}

# column layout of the printed tables that need paragraph columns
_RAGGED, _CENTRED = ">{\\raggedright\\arraybackslash}", ">{\\centering\\arraybackslash}"
LATEX_ALIGN = {
    "config": f"{_RAGGED}p{{0.39\\linewidth}}{_RAGGED}p{{0.55\\linewidth}}",
    "stores": f"{_RAGGED}p{{0.30\\linewidth}}ccccc>{{\\raggedleft\\arraybackslash}}p{{0.12\\linewidth}}",
    "engines": "lc" + "".join(f"{_CENTRED}p{{{width}\\linewidth}}" for width in ("0.15", "0.15", "0.15", "0.17")),
}
# tables whose last row is a total, set off by a rule
LATEX_TOTAL_ROW = {"engines"}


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
        elif name == "payload":
            tex = latex_payload(rows, RUNS["payload"])
        else:
            tex = latex_table([latex_short(h) for h in header], [[latex_short(c) for c in r] for r in rows], LATEX_ALIGN.get(name),
                              total_row=name in LATEX_TOTAL_ROW)
        (args.out / f"table_{name}.tex").write_text(tex, encoding="utf-8")
    md += ["## Sources\n", *(f"- {s}" for s in sources)]
    (args.out / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {len(tables)} table(s) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
