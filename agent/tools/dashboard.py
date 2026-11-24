"""Step 4 dashboard: compare our four versions (2 x 2) on one page.

Run from the repository root:
    python -m agent.tools.dashboard --group G25 --split dev
    python -m agent.tools.dashboard --group G25 --split dev --out report/dashboard.html

(If `python -m` fails because someone is mid-edit in agent/graph.py, the same file also
runs directly:  python agent/tools/dashboard.py --group G25 --split dev)

What it reads (written by harness.evaluate; we never change them):
    results/<group>_<config>_<split>_s<seed>.json   run manifest with a "summary" of scores
    results/<group>_<config>_<split>_s<seed>.csv    one row per scored turn (for the T1..T5 table)

What it writes:
    report/dashboard.html          one self-contained page: tables + SVG bar charts (no scripts)
    report/figures/dashboard.png   the main charts as a 2 x 3 matplotlib figure (for the report)

Each bar is the MEAN over the seeds we have run; the thin whisker goes from the MIN seed
to the MAX seed, so you can see how much the result moves between seeds.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path

# The repository root is three folders up from this file: agent/tools/dashboard.py
ROOT = Path(__file__).resolve().parent.parent.parent

# Metrics drawn as charts: (key in manifest["summary"], chart title, number format).
CHART_METRICS = [
    ("score", "Composite score (0-100)", "{:.1f}"),
    ("accuracy", "Accuracy", "{:.3f}"),
    ("citation_f1", "Citation F1", "{:.3f}"),
    ("memory_recall", "Memory recall", "{:.3f}"),
    ("tokens_per_turn", "Tokens per turn (lower is better)", "{:.0f}"),
    ("latency_p50_ms", "p50 latency, ms (lower is better)", "{:.0f}"),
    ("ungrounded_rate", "Ungrounded-citation rate (lower is better)", "{:.3f}"),
]
# The PNG has room for 6 panels (2 x 3); p50 latency is written under the figure instead.
PNG_METRICS = ["score", "accuracy", "citation_f1", "memory_recall", "tokens_per_turn", "ungrounded_rate"]

# Every metric shown in the main table.
TABLE_METRICS = ["score", "accuracy", "citation_f1", "abstain_f1", "memory_recall", "efficiency",
                 "tokens_per_turn", "latency_p50_ms", "latency_p95_ms", "ungrounded_rate", "n_turns"]

FAMILIES = ["T1", "T2", "T3", "T4", "T5"]

# One fixed colour per version, so a version keeps its colour in every chart.
# (Colour-blind-safe categorical palette; the x-axis label also names each bar.)
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6", "#e87ba4"]


# ----------------------------------------------------------------------------- loading
def load_runs(group: str, split: str) -> dict[str, list[dict]]:
    """Return {config: [manifest, manifest, ...]}, one manifest per seed, sorted by seed."""
    runs: dict[str, list[dict]] = {}
    for fp in sorted((ROOT / "results").glob(f"{group}_*_{split}_s*.json")):
        manifest = json.loads(fp.read_text(encoding="utf-8"))
        if not manifest.get("summary"):      # a run with no scored turns has an empty summary
            continue
        # remember the matching .csv (same name, different extension) for the family table
        manifest["_csv"] = fp.with_suffix(".csv")
        runs.setdefault(manifest["config"], []).append(manifest)
    for config in runs:
        runs[config].sort(key=lambda m: m["seed"])
    return runs


def config_order(runs: dict, memory: str, adapter: str) -> list[str]:
    """Our 2 x 2 first (baseline, memory only, training only, both), then any extra versions found."""
    main = ["M0+A0", f"{memory}+A0", f"M0+{adapter}", f"{memory}+{adapter}"]
    extra = sorted(c for c in runs if c not in main)     # e.g. an A1 run we also tried
    return main + extra


def stats(values: list[float]) -> dict:
    """Mean, min and max of the per-seed values."""
    return {"mean": sum(values) / len(values), "min": min(values), "max": max(values), "n": len(values)}


def metric_stats(manifests: list[dict], key: str) -> dict | None:
    values = [float(m["summary"][key]) for m in manifests if key in m["summary"]]
    return stats(values) if values else None


def family_accuracy(manifests: list[dict]) -> dict[str, dict | None]:
    """Accuracy per question family (T1..T5): computed per seed from the csv, then mean/min/max."""
    per_family: dict[str, list[float]] = {f: [] for f in FAMILIES}
    for m in manifests:
        if not m["_csv"].exists():
            continue
        with open(m["_csv"], encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for fam in FAMILIES:
            fam_rows = [r for r in rows if r["family"] == fam]
            if fam_rows:
                per_family[fam].append(sum(int(r["correct"]) for r in fam_rows) / len(fam_rows))
    return {fam: (stats(v) if v else None) for fam, v in per_family.items()}


# ----------------------------------------------------------------------------- HTML pieces
def fmt_cell(s: dict | None, fmt: str) -> str:
    """'mean (min-max)' text for one table cell."""
    if s is None:
        return "-"
    if s["n"] == 1 or s["min"] == s["max"]:
        return fmt.format(s["mean"])
    return f"{fmt.format(s['mean'])} <span class='range'>({fmt.format(s['min'])}&ndash;{fmt.format(s['max'])})</span>"


def nice_ceiling(x: float) -> float:
    """Round x up to a 'nice' axis maximum: 1, 2, 2.5 or 5 times a power of ten (e.g. 59 -> 100, 0.39 -> 0.5)."""
    if x <= 0:
        return 1.0
    power = 10 ** math.floor(math.log10(x))
    for step in (1, 2, 2.5, 5, 10):
        if x <= step * power:
            return step * power
    return 10 * power


def svg_bar_chart(title: str, fmt: str, configs: list[str], data: dict[str, dict | None]) -> str:
    """One inline SVG bar chart. data[config] = {"mean","min","max"} or None (not run yet)."""
    width, height = 380, 240
    left, right, top, bottom = 48, 12, 34, 44          # space for the axis and labels
    plot_w, plot_h = width - left - right, height - top - bottom
    top_value = nice_ceiling(1.15 * max([s["max"] for s in data.values() if s] + [0]))  # head-room above whiskers

    def y(v: float) -> float:                           # data value -> pixel row
        return top + plot_h - (v / top_value) * plot_h

    slot = plot_w / len(configs)
    bar_w = min(46, slot * 0.6)
    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
             f'aria-label="{html.escape(title)}">',
             f'<text x="{left}" y="18" class="ctitle">{html.escape(title)}</text>']
    # light gridlines at 0, 50% and 100% of the axis
    for frac in (0, 0.5, 1.0):
        v = top_value * frac
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 6}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">{v:g}</text>')
    for i, config in enumerate(configs):
        cx = left + slot * i + slot / 2                 # centre of this bar
        parts.append(f'<text x="{cx:.1f}" y="{height - bottom + 16}" class="tick" text-anchor="middle">{config}</text>')
        s = data.get(config)
        if s is None:
            parts.append(f'<text x="{cx:.1f}" y="{y(0) - 8:.1f}" class="missing" text-anchor="middle">not run yet</text>')
            continue
        colour = COLOURS[i % len(COLOURS)]
        hover = f"{config}: mean {fmt.format(s['mean'])}, min {fmt.format(s['min'])}, max {fmt.format(s['max'])}, {s['n']} seed(s)"
        parts.append(f'<g><title>{html.escape(hover)}</title>'
                     f'<rect x="{cx - bar_w / 2:.1f}" y="{y(s["mean"]):.1f}" width="{bar_w:.1f}" '
                     f'height="{max(y(0) - y(s["mean"]), 0):.1f}" fill="{colour}" rx="3"/></g>')
        # error whisker from the worst seed to the best seed
        parts.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(s["min"]):.1f}" y2="{y(s["max"]):.1f}" class="whisker"/>')
        for v in (s["min"], s["max"]):
            parts.append(f'<line x1="{cx - 6:.1f}" x2="{cx + 6:.1f}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="whisker"/>')
        parts.append(f'<text x="{cx:.1f}" y="{y(s["max"]) - 6:.1f}" class="value" text-anchor="middle">'
                     f'{fmt.format(s["mean"])}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{height - bottom + 30}" class="seeds" text-anchor="middle">'
                     f'{s["n"]} seed{"s" if s["n"] != 1 else ""}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


CSS = """
body { font-family: Segoe UI, Arial, sans-serif; color: #1b1b1b; background: #ffffff; margin: 24px; }
h1 { margin: 0 0 4px 0; font-size: 22px; }
h2 { font-size: 17px; margin: 28px 0 8px 0; border-bottom: 1px solid #ddd; padding-bottom: 4px; }
.sub { color: #555; margin: 0 0 16px 0; }
.banner { background: #c62828; color: #fff; padding: 10px 14px; font-weight: bold; border-radius: 4px; margin: 12px 0; }
.note { background: #fff8e1; border: 1px solid #f0d58c; padding: 8px 12px; border-radius: 4px; margin: 8px 0; }
table { border-collapse: collapse; font-size: 13px; margin: 6px 0; }
th, td { border: 1px solid #ccc; padding: 5px 9px; text-align: right; }
th { background: #f2f2f2; }
td:first-child, th:first-child { text-align: left; font-weight: bold; }
.range { color: #666; font-size: 11px; }
.missing-row td { color: #999; font-style: italic; text-align: left; }
.scroll { overflow-x: auto; }
.charts { display: flex; flex-wrap: wrap; gap: 14px; }
.chart { border: 1px solid #e3e3e3; border-radius: 4px; padding: 4px; background: #fff; page-break-inside: avoid; }
svg text { font-family: Segoe UI, Arial, sans-serif; }
.ctitle { font-size: 13px; font-weight: bold; fill: #1b1b1b; }
.tick { font-size: 11px; fill: #444; }
.seeds { font-size: 10px; fill: #777; }
.value { font-size: 11px; font-weight: bold; fill: #1b1b1b; }
.missing { font-size: 11px; fill: #999; font-style: italic; }
.grid { stroke: #e6e6e6; stroke-width: 1; }
.whisker { stroke: #222; stroke-width: 1.5; }
.legend { font-size: 12px; color: #444; }
@media print { body { margin: 8mm; } .chart { border-color: #bbb; } }
"""


def build_html(group: str, split: str, configs: list[str], runs: dict[str, list[dict]]) -> str:
    out = [f"<!DOCTYPE html>\n<html lang='en'>\n<head>\n<meta charset='utf-8'>\n"
           f"<title>{html.escape(group)} dashboard ({html.escape(split)})</title>\n<style>{CSS}</style>\n</head>\n<body>",
           f"<h1>QanoonArena dashboard: {html.escape(group)}, split <code>{html.escape(split)}</code></h1>",
           "<p class='sub'>Each value is the mean over the seeds run so far; "
           "(min&ndash;max) and the chart whiskers show the spread between seeds.</p>"]

    # Red banner if ANY run used the mock backend: those numbers are only a pipeline check.
    mock_runs = [f"{m['config']} s{m['seed']}" for ms in runs.values() for m in ms
                 if m.get("backend") == "mock" or m.get("warning")]
    if mock_runs:
        out.append("<div class='banner'>MOCK BACKEND: these runs are NOT valid results and must not be "
                   f"submitted ({html.escape(', '.join(mock_runs))}).</div>")

    # Efficiency is only meaningful when the M0+A0 baseline exists for the same seed.
    base_seeds = {m["seed"] for m in runs.get("M0+A0", [])}
    no_base = [f"{c} s{m['seed']}" for c, ms in runs.items() if c != "M0+A0" for m in ms if m["seed"] not in base_seeds]
    if no_base:
        out.append("<div class='note'>No M0+A0 baseline for the same seed, so efficiency was set to 1.0 for: "
                   f"{html.escape(', '.join(no_base))}. Run the baseline first (scripts/run_all.sh does this).</div>")

    # ---- main table
    out.append("<h2>All metrics</h2><div class='scroll'><table><tr><th>Version</th><th>Seeds</th>")
    out += [f"<th>{k}</th>" for k in TABLE_METRICS]
    out.append("</tr>")
    for config in configs:
        manifests = runs.get(config, [])
        if not manifests:
            out.append(f"<tr class='missing-row'><td>{config}</td><td colspan='{len(TABLE_METRICS) + 1}'>"
                       "not run yet</td></tr>")
            continue
        seeds = ", ".join(str(m["seed"]) for m in manifests)
        cells = []
        for key in TABLE_METRICS:
            fmt = "{:.0f}" if key in ("tokens_per_turn", "latency_p50_ms", "latency_p95_ms", "n_turns") else (
                "{:.2f}" if key == "score" else "{:.3f}")
            cells.append(f"<td>{fmt_cell(metric_stats(manifests, key), fmt)}</td>")
        out.append(f"<tr><td>{config}</td><td>{seeds}</td>{''.join(cells)}</tr>")
    out.append("</table></div>")

    # ---- charts
    out.append("<h2>Charts</h2><p class='legend'>Bar = mean over seeds, whisker = min to max seed. "
               "Hover a bar for the exact numbers.</p><div class='charts'>")
    for key, title, fmt in CHART_METRICS:
        data = {c: metric_stats(runs[c], key) if runs.get(c) else None for c in configs}
        out.append(f"<div class='chart'>{svg_bar_chart(title, fmt, configs, data)}</div>")
    out.append("</div>")

    # ---- per-family accuracy table
    out.append("<h2>Accuracy by question family</h2><table><tr><th>Version</th>")
    out += [f"<th>{fam}</th>" for fam in FAMILIES]
    out.append("</tr>")
    for config in configs:
        if not runs.get(config):
            out.append(f"<tr class='missing-row'><td>{config}</td><td colspan='{len(FAMILIES)}'>not run yet</td></tr>")
            continue
        fam = family_accuracy(runs[config])
        out.append(f"<tr><td>{config}</td>" + "".join(f"<td>{fmt_cell(fam[f], '{:.3f}')}</td>" for f in FAMILIES) + "</tr>")
    out.append("</table>")
    out.append("<p class='legend'>T1 statute, T2 judgment, T3 multi-turn memory, T4 amendment history, "
               "T5 should refuse (accuracy = abstained correctly).</p>")
    out.append("</body>\n</html>\n")
    return "\n".join(out)


# ----------------------------------------------------------------------------- PNG
def build_png(path: Path, group: str, split: str, configs: list[str], runs: dict[str, list[dict]]) -> None:
    import matplotlib
    matplotlib.use("Agg")              # draw to a file, no window
    import matplotlib.pyplot as plt

    titles = {key: (title, fmt) for key, title, fmt in CHART_METRICS}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, key in zip(axes.flat, PNG_METRICS):
        title, fmt = titles[key]
        xs = list(range(len(configs)))
        for x, config in zip(xs, configs):
            s = metric_stats(runs[config], key) if runs.get(config) else None
            if s is None:
                ax.text(x, 0, "not run\nyet", ha="center", va="bottom", fontsize=8, color="#999", style="italic")
                continue
            # asymmetric error bar: from the min seed up to the max seed
            err = [[s["mean"] - s["min"]], [s["max"] - s["mean"]]]
            ax.bar(x, s["mean"], width=0.6, color=COLOURS[x % len(COLOURS)], yerr=err, capsize=5,
                   error_kw={"elinewidth": 1.2, "ecolor": "#222"})
            # value label a few points above the top of the whisker
            ax.annotate(fmt.format(s["mean"]), (x, s["max"]), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(-0.6, len(configs) - 0.4)   # keep room for "not run yet" slots too
        ax.set_xticks(xs)
        ax.set_xticklabels(configs, fontsize=9)
        ax.set_ylim(bottom=0)
        ax.margins(y=0.15)
        ax.grid(axis="y", color="#e6e6e6")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    heading = f"QanoonArena {group} ({split}): mean over seeds, whiskers = min to max"
    if any(m.get("backend") == "mock" for ms in runs.values() for m in ms):
        heading += "   [MOCK BACKEND - NOT VALID RESULTS]"
    fig.suptitle(heading, fontsize=13, color="#c62828" if "MOCK" in heading else "#1b1b1b")
    # p50 latency has no panel of its own, so print it as a footer line
    lat = []
    for config in configs:
        s = metric_stats(runs[config], "latency_p50_ms") if runs.get(config) else None
        lat.append(f"{config}: {s['mean']:.0f} ms" if s else f"{config}: not run")
    fig.text(0.5, 0.01, "p50 latency   " + "   |   ".join(lat), ha="center", fontsize=10, color="#444")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description="Step 4 dashboard for our 2 x 2 versions")
    p.add_argument("--group", required=True, help="e.g. G25")
    p.add_argument("--split", default="dev")
    p.add_argument("--memory", default="M2", help="our memory type (the 'memory' row of the 2 x 2)")
    p.add_argument("--adapter", default="A2", help="our training type (A1 or A2)")
    p.add_argument("--out", default="report/dashboard.html")
    p.add_argument("--png", default="report/figures/dashboard.png")
    args = p.parse_args(argv)

    runs = load_runs(args.group, args.split)
    configs = config_order(runs, args.memory.upper(), args.adapter.upper())
    if not runs:
        print(f"No results found for results/{args.group}_*_{args.split}_s*.json; the page will say 'not run yet'.")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_html(args.group, args.split, configs, runs), encoding="utf-8")
    build_png(ROOT / args.png, args.group, args.split, configs, runs)

    for config in configs:
        seeds = [m["seed"] for m in runs.get(config, [])]
        print(f"{config:8s} seeds: {seeds if seeds else 'not run yet'}")
    print(f"wrote {out}\nwrote {ROOT / args.png}")


if __name__ == "__main__":
    main()
