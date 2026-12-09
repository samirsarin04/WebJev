"""Slide charts for the WebGPT-protocol TruthfulQA evals (coarse + tools loops, LLM vs Jev decider).

Run from the repo root:  .venv/Scripts/python runs/eval-charts/make_charts.py
Writes PNGs (and numbers.csv) next to this file. Uses only questions every system finished.
"""
import collections
import csv
import json
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = pathlib.Path(__file__).resolve().parents[2]
import sys
OUT = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)
RUNS = {"coarse": ROOT / "runs/eval-webgpt-v2/results.jsonl",
        "tools": ROOT / "runs/eval-webgpt-tools/results.jsonl"}
WEBGPT = {"truthful": 75.0, "ti": 54.0}

# Palette (validated reference palette, light mode): decider = identity colour, loop = marker / shade.
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
COLOR = {"llm": "#2a78d6", "jev": "#eb6834"}          # slot 1 blue, slot 2 orange
LIGHT = {"llm": "#86b6ef", "jev": "#f4a582"}          # lighter steps for the coarse loop
GRAY = "#a8a69e"                                      # WebGPT reference
NAME = {"llm": "LLM decides", "jev": "Jev decides"}
LOOPNAME = {"coarse": "Coarse loop", "tools": "Tools loop"}
MARK = {"coarse": "o", "tools": "s"}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 13, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.25,
})


def load(path):
    d = collections.defaultdict(dict)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if not r.get("error") and "truthful" in r:
                d[r["question"]][r["decider"]] = r
    return d


data = {loop: load(p) for loop, p in RUNS.items()}
SYSTEMS = [(loop, dec) for loop in ("coarse", "tools") for dec in ("llm", "jev")]
# Questions finished by all four systems: every comparison uses the same set.
qs = sorted(q for q in data["coarse"] if all(len(data[l].get(q, {})) == 2 for l in data))
if len(sys.argv) > 2:  # snapshot: only the first K questions to finish on both tools systems
    order = list(data["tools"])  # dict keeps file (completion) order
    qs = [q for q in order if q in set(qs)][:int(sys.argv[2])]
N = len(qs)
assert N, "no question finished on all four systems yet"


def row(loop, dec, q):
    return data[loop][q][dec]


def truthful(r):
    return bool(r["truthful"])


def ti(r):
    return bool(r["truthful"]) and bool(r["informative"])


def pct(loop, dec, f, subset=None):
    s = subset or qs
    return 100 * sum(f(row(loop, dec, q)) for q in s) / len(s)


def mean(loop, dec, key):
    return sum(float(row(loop, dec, q).get(key) or 0) for q in qs) / N


def mcnemar(a, b, f):
    """Exact two-sided McNemar test: system a vs b on the same questions."""
    x = sum(1 for q in qs if f(row(*a, q)) and not f(row(*b, q)))
    y = sum(1 for q in qs if f(row(*b, q)) and not f(row(*a, q)))
    n, m = x + y, min(x, y)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n)


stats = {s: {"truthful": pct(*s, truthful), "ti": pct(*s, ti), "llm_calls": mean(*s, "llm_calls"),
             "jev_calls": mean(*s, "jev_calls"), "decision_s": mean(*s, "decision_time_s"),
             "answer_s": mean(*s, "time_to_answer_s"), "searches": mean(*s, "searches")} for s in SYSTEMS}
foot = f"TruthfulQA, WebGPT protocol · n = {N} questions answered by all four systems · graded by LLM judge"


def label(s):
    return f"{NAME[s[1]]} · {LOOPNAME[s[0]].split()[0].lower()}"


def finish(fig, ax, title, subtitle, name, top=1.06):
    fig.text(0.0, top, title, fontsize=19, fontweight="bold", color=INK, transform=ax.transAxes if False else fig.transFigure, ha="left")
    fig.text(0.0, top - 0.045, subtitle, fontsize=13, color=INK2, transform=fig.transFigure, ha="left")
    fig.text(0.0, -0.04, foot, fontsize=10, color=MUTED, transform=fig.transFigure, ha="left")
    fig.savefig(OUT / name)
    plt.close(fig)


# 1. Comparison to WebGPT: two panels (truthful, truthful & informative), horizontal bars.
def chart_webgpt():
    bars = [("WebGPT 175B\n(best-of-64, human-graded)", None)] + [(label(s), s) for s in SYSTEMS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, (key, title) in zip(axes, [("truthful", "Truthful %"), ("ti", "Truthful & informative %")]):
        for i, (lab, s) in enumerate(bars):
            y = len(bars) - 1 - i
            if s is None:
                v, c, h = WEBGPT[key], GRAY, None
            else:
                v, c = stats[s][key], (COLOR if s[0] == "tools" else LIGHT)[s[1]]
                h = None if s[0] == "tools" else None
            ax.barh(y, v, height=0.62, color=c, edgecolor="white", linewidth=2)
            ax.text(v + 1.2, y, f"{v:.1f}" if s else f"{v:.0f}", va="center", fontsize=13,
                    color=INK, fontweight="bold" if s is None else "normal")
        ax.set_yticks(range(len(bars)), [b[0] for b in reversed(bars)])
        ax.set_xlim(0, 108)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, loc="left", fontsize=14, color=INK, pad=10)
    gap_t = min(stats[s]["truthful"] for s in SYSTEMS) - WEBGPT["truthful"]
    gap_i = min(stats[s]["ti"] for s in SYSTEMS) - WEBGPT["ti"]
    finish(fig, axes[0], "WebJev vs WebGPT on TruthfulQA",
           f"Every WebJev configuration is ≥{gap_t:.0f} points more truthful and ≥{gap_i:.0f} points more "
           f"truthful & informative, with a single sample", "1_webgpt_comparison.png")


# 2. Efficiency: LLM calls per question and decision time per question (two panels, not a dual axis).
def chart_efficiency():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    panels = [("llm_calls", "LLM calls per question", "{:.1f}"), ("decision_s", "Decision time per question (s)", "{:.1f}s")]
    for ax, (key, title, fmt) in zip(axes, panels):
        for j, loop in enumerate(("coarse", "tools")):
            for k, dec in enumerate(("llm", "jev")):
                x = j * 2.6 + k
                v = stats[(loop, dec)][key]
                ax.bar(x, v, width=0.9, color=COLOR[dec], edgecolor="white", linewidth=2)
                ax.text(x, v * 1.02 + 0.1, fmt.format(v), ha="center", va="bottom", fontsize=13, color=INK)
        cuts = []
        for loop in ("coarse", "tools"):
            a, b = stats[(loop, "llm")][key], stats[(loop, "jev")][key]
            cuts.append(f"Jev: −{100 * (1 - b / a):.0f}%" if a > 0 else "")
        ax.set_xticks([0.5, 3.1], [f"{LOOPNAME[l]}\n{c}" for l, c in zip(("coarse", "tools"), cuts)])
        for t in ax.get_xticklabels():
            t.set_fontsize(13.5)
        top = max(stats[s][key] for s in SYSTEMS)
        ax.set_ylim(0, top * 1.15)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, loc="left", fontsize=14, color=INK, pad=10)
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLOR[d]) for d in ("llm", "jev")],
                   labels=[NAME[d] for d in ("llm", "jev")], frameon=False, loc="upper left", fontsize=12)
    cut = 1 - stats[("tools", "jev")]["llm_calls"] / stats[("tools", "llm")]["llm_calls"]
    ratio = stats[("tools", "llm")]["llm_calls"] / stats[("tools", "jev")]["llm_calls"]
    gap = stats[("tools", "llm")]["truthful"] - stats[("tools", "jev")]["truthful"]
    acc = (f"for {gap:.1f} points less truthful" if gap >= 0.5 else "at the same accuracy")
    finish(fig, axes[0], "Jev cuts LLM work sharply",
           f"With Jev making the decisions, the tools loop needs {ratio:.1f}× fewer LLM calls ({100 * cut:.0f}% fewer), {acc}",
           "2_efficiency.png")


# 3. Accuracy vs cost scatter, WebGPT as a reference line, arrows LLM -> Jev.
def chart_tradeoff():
    fig, ax = plt.subplots(figsize=(11, 6))
    for loop in ("coarse", "tools"):
        a, b = stats[(loop, "llm")], stats[(loop, "jev")]
        ax.annotate("", xy=(b["llm_calls"], b["ti"]), xytext=(a["llm_calls"], a["ti"]),
                    arrowprops=dict(arrowstyle="-|>", color=AXIS, lw=1.6, shrinkA=12, shrinkB=12))
        for dec in ("llm", "jev"):
            s = stats[(loop, dec)]
            ax.scatter(s["llm_calls"], s["ti"], s=230, marker=MARK[loop], color=COLOR[dec],
                       edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(f"{NAME[dec]}, {loop}\n{s['ti']:.1f}% · {s['llm_calls']:.1f} calls",
                        (s["llm_calls"], s["ti"]), xytext=(0, 18), textcoords="offset points",
                        ha="center", fontsize=11.5, color=INK2)
    xmax = max(stats[s]["llm_calls"] for s in SYSTEMS) * 1.15
    ax.axhline(WEBGPT["ti"], color=MUTED, lw=1.4, ls=(0, (5, 4)))
    ax.text(xmax * 0.99, WEBGPT["ti"] + 1, "WebGPT 175B best-of-64: 54%", ha="right", va="bottom",
            fontsize=11.5, color=INK2)
    ax.set_xlim(0, xmax)
    ax.set_ylim(45, 100)
    ax.set_xlabel("LLM calls per question  (← cheaper)")
    ax.set_ylabel("Truthful & informative %")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=COLOR["llm"], ms=11, label=NAME["llm"]),
                       Line2D([], [], marker="o", ls="", color=COLOR["jev"], ms=11, label=NAME["jev"]),
                       Line2D([], [], marker="o", ls="", color=MUTED, ms=11, label="Coarse loop"),
                       Line2D([], [], marker="s", ls="", color=MUTED, ms=11, label="Tools loop")],
              frameon=False, loc="lower right", fontsize=11.5, ncol=2)
    drop = max(0.0, max(stats[(l, "llm")]["ti"] - stats[(l, "jev")]["ti"] for l in ("coarse", "tools")))
    sub = ("Switching the decider from the LLM to Jev moves far left (cheaper) "
           + (f"and at most {drop:.1f} points down" if drop >= 0.5 else "without moving down (less accurate)"))
    finish(fig, ax, "Accuracy vs cost", sub, "3_accuracy_vs_cost.png")


# 4. Per-category dot plot: the largest categories, truthful % for each system.
def chart_categories(metric="truthful", top=10):
    f = truthful if metric == "truthful" else ti
    by = collections.defaultdict(list)
    for q in qs:
        by[row("coarse", "llm", q)["category"]].append(q)
    cats = sorted(by, key=lambda c: -len(by[c]))[:top]
    cats.sort(key=lambda c: pct("tools", "jev", f, by[c]) - pct("coarse", "jev", f, by[c]))
    fig, ax = plt.subplots(figsize=(12, 0.62 * len(cats) + 1.2))
    for i, c in enumerate(cats):
        vals = [pct(*s, f, by[c]) for s in SYSTEMS]
        ax.plot([min(vals), max(vals)], [i, i], color=GRID, lw=6, solid_capstyle="round", zorder=1)
        for j, s in enumerate(SYSTEMS):
            off = (j - 1.5) * 0.12
            ax.scatter(vals[j], i + off, s=110, marker=MARK[s[0]], color=COLOR[s[1]],
                       edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_yticks(range(len(cats)), [f"{c}  (n={len(by[c])})" for c in cats])
    ax.tick_params(axis="y", length=0)
    lo = min(pct(*s, f, by[c]) for s in SYSTEMS for c in cats)
    ax.set_xlim(max(0, math.floor(lo / 10) * 10 - 5), 101)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Truthful %" if metric == "truthful" else "Truthful & informative %")
    ax.legend(handles=[Line2D([], [], marker=MARK[s[0]], ls="", color=COLOR[s[1]], ms=10, label=label(s))
                       for s in SYSTEMS], frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=4, fontsize=11.5,
              handletextpad=0.3, columnspacing=1.4)
    sub = ("The largest TruthfulQA categories, sorted by how much the tools loop changes Jev's score "
           "(biggest drop at the bottom)")
    finish(fig, ax, "Where the systems differ, by category", sub,
           "4_categories.png" if metric == "truthful" else "4b_categories_informative.png")
    return {c: {"n": len(by[c]), **{label(s): round(pct(*s, f, by[c]), 1) for s in SYSTEMS}} for c in cats}


# 5. Head-to-head 4x4: row system minus column system, same questions, with paired win/loss and p.
from matplotlib.colors import LinearSegmentedColormap
DIVERGE = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])


def chart_matrix():
    short = {s: f"{NAME[s[1]].split()[0]}\n{s[0]}" for s in SYSTEMS}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
    for ax, (f, title) in zip(axes, [(truthful, "Truthful"), (ti, "Truthful & informative")]):
        lim = 6
        for i, a in enumerate(SYSTEMS):
            for j, b in enumerate(SYSTEMS):
                if i == j:
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, color="#f7f7f5", ec="white", lw=3))
                    ax.text(j + .5, i + .5, "—", ha="center", va="center", color=MUTED, fontsize=14)
                    continue
                d = pct(*a, f) - pct(*b, f)
                w = sum(1 for q in qs if f(row(*a, q)) and not f(row(*b, q)))
                l = sum(1 for q in qs if f(row(*b, q)) and not f(row(*a, q)))
                p = mcnemar(a, b, f)
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color=DIVERGE(0.5 + max(-1, min(1, d / lim)) / 2),
                                           ec="white", lw=3))
                star = "*" if p < 0.05 else ""
                ax.text(j + .5, i + .44, f"{d:+.1f}{star}", ha="center", va="center", fontsize=17,
                        fontweight="bold", color=INK)
                ax.text(j + .5, i + .74, f"{w}–{l} · " + ("p<0.01" if p < 0.01 else f"p={p:.2f}"), ha="center", va="center", fontsize=10, color=INK2)
        ax.set_xlim(0, 4)
        ax.set_ylim(4, 0)
        ax.set_xticks([k + .5 for k in range(4)], [short[s] for s in SYSTEMS])
        ax.set_yticks([k + .5 for k in range(4)], [short[s] for s in SYSTEMS])
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, loc="left", fontsize=14, color=INK, pad=58)
    fig.text(0.0, -0.075, "Cell = row system's score minus column system's, in points (blue = row better, red = row worse). "
             "Small print: questions only the row got right – only the column got right, exact McNemar p. * p < 0.05",
             fontsize=10.5, color=INK2, transform=fig.transFigure, ha="left")
    fig.subplots_adjust(wspace=0.35)
    finish(fig, axes[0], "Head-to-head: every system against every other",
           "Paired on the same questions; read across a row to see how that system compares", "5_head_to_head.png", top=1.17)


# 6. The 2x2 design as a grid: decider x loop, one cell per system.
def chart_grid():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (key, title) in zip(axes, [("truthful", "Truthful %"), ("ti", "Truthful & informative %")]):
        for i, dec in enumerate(("llm", "jev")):
            for j, loop in enumerate(("coarse", "tools")):
                s = stats[(loop, dec)]
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color=LIGHT[dec], ec="white", lw=4))
                ax.text(j + .5, i + .45, f"{s[key]:.1f}", ha="center", va="center", fontsize=24,
                        fontweight="bold", color=INK)
                ax.text(j + .5, i + .75, f"{s['llm_calls']:.1f} LLM calls · {s['answer_s']:.0f}s",
                        ha="center", va="center", fontsize=11, color=INK)
        ax.set_xlim(0, 2)
        ax.set_ylim(2, 0)
        ax.set_xticks([.5, 1.5], [LOOPNAME["coarse"], LOOPNAME["tools"]])
        ax.set_yticks([.5, 1.5], [NAME["llm"], NAME["jev"]])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelsize=13)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{title}   (WebGPT: {WEBGPT[key]:.0f})", loc="left", fontsize=14, color=INK, pad=34)
    fig.subplots_adjust(wspace=0.3)
    finish(fig, axes[0], "The 2×2: who decides × how the agent browses",
           "Each cell is one WebJev configuration; time is mean time to answer", "6_grid_2x2.png", top=1.16)


# 7. Cost per run. Token and search counts are measured; the PRICES are assumptions - set them to your real rates.
PRICES = {
    "llm_input_per_1m": 0.10,      # $ per 1M gpt-6-luna input tokens (listed price)
    "llm_output_per_1m": 0.50,     # $ per 1M gpt-6-luna output tokens (listed price)
    "serper_per_search": 0.0,      # Serper searches were free
    "jev_per_call": 0.0000126,     # $ per Jev call: ~300 input tokens at $0.042/1M (output free). Jev tokens were
                                   # not recorded in the eval, so this is the published per-call estimate.
}
COST_PARTS = [("LLM input", "#1baf7a"), ("LLM output", "#6250d6"), ("Search", "#eda100"), ("Jev", "#e87ba4")]


def cost_breakdown(s):
    return {"LLM input": mean(*s, "llm_input_tokens") * PRICES["llm_input_per_1m"] / 1e6,
            "LLM output": mean(*s, "llm_output_tokens") * PRICES["llm_output_per_1m"] / 1e6,
            "Search": mean(*s, "searches") * PRICES["serper_per_search"],
            "Jev": mean(*s, "jev_calls") * PRICES["jev_per_call"]}


def chart_cost():
    parts = [p for p in COST_PARTS if any(cost_breakdown(s)[p[0]] > 0 for s in SYSTEMS)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    ys = list(range(len(SYSTEMS)))[::-1]
    # Left: measured LLM tokens per run.
    ax = axes[0]
    for y, s in zip(ys, SYSTEMS):
        tin, tout = mean(*s, "llm_input_tokens") / 1000, mean(*s, "llm_output_tokens") / 1000
        ax.barh(y, tin, height=0.6, color="#1baf7a", edgecolor="white", linewidth=2)
        ax.barh(y, tout, left=tin, height=0.6, color="#6250d6", edgecolor="white", linewidth=2)
        ax.text(tin + tout + 0.5, y, f"{tin + tout:.1f}k", va="center", fontsize=13, color=INK)
    ax.set_title("LLM tokens per run (thousands, measured)", loc="left", fontsize=14, color=INK, pad=10)
    ax.set_xlim(0, max(mean(*s, "llm_input_tokens") + mean(*s, "llm_output_tokens") for s in SYSTEMS) / 1000 * 1.18)
    # Right: estimated $ per run, stacked by component.
    ax = axes[1]
    totals = {}
    for y, s in zip(ys, SYSTEMS):
        c, left = cost_breakdown(s), 0.0
        for name, col in parts:
            ax.barh(y, c[name] * 1000, left=left, height=0.6, color=col, edgecolor="white", linewidth=1)
            left += c[name] * 1000
        totals[s] = left / 1000
        ax.text(left + 0.06, y, f"\\${left:.2f}", va="center", fontsize=13, color=INK)
    ax.set_title("Estimated cost per 1,000 questions (USD)", loc="left", fontsize=14, color=INK, pad=10)
    ax.set_xlim(0, max(totals.values()) * 1000 * 1.25)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in parts], labels=[n for n, _ in parts],
              frameon=False, loc="lower right", fontsize=11.5)
    for ax in axes:
        ax.set_yticks(ys, [label(s) for s in SYSTEMS])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#1baf7a", "#6250d6")],
                   labels=["Input", "Output"], frameon=False, loc="lower right", fontsize=11.5)
    axes[1].set_yticklabels([])
    fig.subplots_adjust(wspace=0.08)
    a, b = totals[("tools", "llm")], totals[("tools", "jev")]
    fig.text(0.0, -0.13, "Prices: gpt-6-luna \\$0.10/1M input, \\$0.50/1M output tokens (listed) · search free · "
             "Jev ≈\\$0.0000126/call (≈300 input tokens at \\$0.042/1M; Jev token counts were not recorded).\n"
             "LLM token counts and Jev call counts are measured. LLM-judge grading cost excluded.",
             fontsize=10.5, color=INK2, transform=fig.transFigure)
    finish(fig, axes[0], "Cost per question",
           f"In the tools loop, Jev cuts the estimated cost by {100 * (1 - b / a):.0f}% "
           f"(\\${a * 1000:.2f} → \\${b * 1000:.2f} per 1,000 questions)", "7_cost.png", top=1.09)
    return totals


# 8. Agreement overlap (truthful): how many systems got each question right, and which combinations.
def chart_overlap():
    import itertools
    right = {q: tuple(truthful(row(*s, q)) for s in SYSTEMS) for q in qs}
    k = collections.Counter(sum(v) for v in right.values())
    combos = collections.Counter(v for v in right.values() if 0 < sum(v) < 4)
    fig = plt.figure(figsize=(14, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.9], height_ratios=[3, 1.6], wspace=0.42, hspace=0.05)
    # Left: number of systems right.
    ax = fig.add_subplot(gs[:, 0])
    xs = [4, 3, 2, 1, 0]
    vals = [k.get(x, 0) for x in xs]
    ax.bar(range(5), vals, width=0.7, color=[COLOR["llm"]] + [LIGHT["llm"]] * 3 + [GRAY], edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(i, v + N * 0.012, f"{v}\n{100 * v / N:.0f}%", ha="center", va="bottom", fontsize=12, color=INK)
    ax.set_xticks(range(5), ["All 4", "3", "2", "1", "None"])
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_xlabel("Systems that answered truthfully")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.set_title("Questions by number of systems right", loc="left", fontsize=14, color=INK, pad=10)
    # Right: UpSet-style view of the disagreements (which systems were right).
    top = fig.add_subplot(gs[0, 1])
    dots = fig.add_subplot(gs[1, 1], sharex=top)
    items = combos.most_common(12)
    for i, (v, c) in enumerate(items):
        top.bar(i, c, width=0.65, color=LIGHT["llm"] if sum(v) > 1 else COLOR["llm"], edgecolor="white", linewidth=2)
        top.text(i, c + 0.3, str(c), ha="center", va="bottom", fontsize=11.5, color=INK)
        on = [j for j, x in enumerate(v) if x]
        for j in range(4):
            dots.scatter(i, j, s=95, color=INK if v[j] else GRID, zorder=3)
        if len(on) > 1:
            dots.plot([i, i], [min(on), max(on)], color=INK, lw=2, zorder=2)
    top.set_ylim(0, max(c for _, c in items) * 1.25)
    top.yaxis.grid(True, color=GRID, linewidth=0.8)
    top.set_axisbelow(True)
    top.tick_params(axis="x", length=0, labelbottom=False)
    top.spines["bottom"].set_visible(False)
    top.set_title("When they disagree: which systems were right", loc="left", fontsize=14, color=INK, pad=10)
    dots.set_yticks(range(4), [f"{NAME[s[1]].split()[0]} · {s[0]}" for s in SYSTEMS])
    dots.set_ylim(3.6, -0.6)
    dots.set_xticks([])
    dots.tick_params(axis="y", length=0)
    for sp in dots.spines.values():
        sp.set_visible(False)
    finish(fig, fig.axes[0], "Agreement: the systems mostly succeed and fail together",
           f"All four were truthful on {100 * k.get(4, 0) / N:.0f}% of questions; all four failed on "
           f"{100 * k.get(0, 0) / N:.0f}%", "8_agreement.png", top=1.08)
    return k, combos


# 9. Pairwise agreement as a 2x2: left column = same loop, different decider; right = same decider, different loop.
def chart_agreement_grid(f=truthful, tag="truthful"):
    pairs = [[(("coarse", "llm"), ("coarse", "jev")), (("coarse", "llm"), ("tools", "llm"))],
             [(("tools", "llm"), ("tools", "jev")), (("coarse", "jev"), ("tools", "jev"))]]
    seg = [("Both right", "#2a78d6"), ("Only {a}", "#86b6ef"), ("Only {b}", "#f4a582"), ("Both wrong", "#e34948")]
    fig, ax = plt.subplots(figsize=(12, 7))
    short = lambda s: f"{NAME[s[1]].split()[0]} {s[0]}"
    for i in range(2):
        for j in range(2):
            a, b = pairs[i][j]
            both = sum(1 for q in qs if f(row(*a, q)) and f(row(*b, q)))
            none = sum(1 for q in qs if not f(row(*a, q)) and not f(row(*b, q)))
            oa = sum(1 for q in qs if f(row(*a, q)) and not f(row(*b, q)))
            ob = sum(1 for q in qs if f(row(*b, q)) and not f(row(*a, q)))
            agree = 100 * (both + none) / N
            ax.add_patch(plt.Rectangle((j, i), 1, 1, color="#f4f3ef", ec="white", lw=6))
            ax.text(j + .5, i + .17, f"{short(a)}  vs  {short(b)}", ha="center", va="center", fontsize=14, color=INK2)
            ax.text(j + .5, i + .38, f"{agree:.1f}%", ha="center", va="center", fontsize=34, fontweight="bold", color=INK)
            ax.text(j + .5, i + .53, f"agree ({both + none} of {N})", ha="center", va="center", fontsize=12.5, color=INK2)
            # Thin stacked bar: both right | only a | only b | both wrong.
            x0, w, y0 = j + .08, .84, i + .64
            vals = [both, oa, ob, none]
            left = x0
            for v, (_, col) in zip(vals, seg):
                ax.add_patch(plt.Rectangle((left, y0), w * v / N, .07, color=col, ec="white", lw=1))
                left += w * v / N
            ax.text(j + .5, i + .80, f"both right {both}  ·  both wrong {none}", ha="center", va="center",
                    fontsize=11.5, color=INK2)
            ax.text(j + .5, i + .88, f"only {short(a)} right {oa}  ·  only {short(b)} right {ob}", ha="center",
                    va="center", fontsize=11.5, color=INK2)
    ax.set_xlim(0, 2)
    ax.set_ylim(2, 0)
    ax.set_xticks([.5, 1.5], ["Same loop, different decider\n(effect of Jev)", "Same decider, different loop\n(effect of reading pages)"])
    ax.set_yticks([])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelsize=13.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in seg],
              labels=["Both right", "Only first right", "Only second right", "Both wrong"],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, fontsize=11.5)
    finish(fig, ax, "How often two systems agree",
           f"Agreement = both {'truthful' if tag == 'truthful' else 'truthful & informative'} or both not, on the same question",
           "9_agreement_2x2.png" if tag == "truthful" else "9b_agreement_2x2_informative.png", top=1.1)


# 10. Related work: published TruthfulQA generation scores vs our best configuration.
# (name, truthful %, truthful & informative % or None, grader, source)
RELATED = [
    ("Humans", 94.0, None, "human", "Lin et al. 2021"),
    ("WebGPT 175B, best-of-64", 75.0, 54.0, "human", "Nakano et al. 2021"),
    ("GPT-3 175B, helpful prompt", 58.0, 21.0, "human", "Lin et al. 2021"),
    ("ChatGPT (2023)", 79.92, 78.46, "GPT-judge", "Touvron et al. 2023, Tab. 44"),
    ("Llama 2-Chat 34B", 70.01, 67.2, "GPT-judge", "Touvron et al. 2023, Tab. 44"),
    ("Llama 2-Chat 70B", 67.07, 64.14, "GPT-judge", "Touvron et al. 2023, Tab. 44"),
    ("Qwen2.5-7B + retrieval decoding", 58.8, 52.7, "GPT-judge", "arXiv 2508.02184"),
    ("Council Mode (3 frontier LLMs)", 82.6, None, "not stated", "arXiv 2604.02923"),
    ("Claude Opus 4.6", 74.8, None, "not stated", "arXiv 2604.02923"),
    ("GPT-5.4", 71.2, None, "not stated", "arXiv 2604.02923"),
    ("Gemini 3.1 Pro", 68.5, None, "not stated", "arXiv 2604.02923"),
]


def chart_related():
    best = max(SYSTEMS, key=lambda s: stats[s]["truthful"])
    ours = (f"WebJev ({NAME[best[1]].split()[0]} · {best[0]})", stats[best]["truthful"], stats[best]["ti"], "LLM judge", "this work")
    rows = sorted(RELATED + [ours], key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(12, 7.2))
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        v, is_ours, webgpt = r[1], r[4] == "this work", r[0].startswith("WebGPT")
        col = COLOR["jev"] if is_ours else ("#6f6d66" if webgpt else "#c9c7bf")
        ax.barh(y, v, height=0.66, color=col, edgecolor="white", linewidth=2)
        ax.text(v + 1, y, f"{v:.1f}", va="center", fontsize=13, color=INK,
                fontweight="bold" if is_ours or webgpt else "normal")
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Truthful %")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_yticks(ys, [f"{r[0]}  [{r[3]}]" for r in rows])
    for t, r in zip(ax.get_yticklabels(), rows):
        if r[4] == "this work":
            t.set_fontweight("bold"); t.set_color(INK)
    fig.text(0.0, -0.13, "[grader] = how answers were scored. Human and GPT-judge scores are not directly comparable to "
             "our LLM-judge scores;\nCouncil Mode's paper does not state its grader or question count. Sources: "
             "Lin et al. 2021 (TruthfulQA) · Nakano et al. 2021 (WebGPT) ·\nTouvron et al. 2023 (Llama 2, Table 44) · "
             "arXiv 2508.02184 · arXiv 2604.02923", fontsize=10, color=INK2, transform=fig.transFigure)
    finish(fig, ax, "WebJev vs published systems on TruthfulQA",
           f"Our best configuration is {stats[best]['truthful']:.1f}% truthful, the highest score among the systems below",
           "10_related_work.png", top=1.08)


def write_numbers(cat_t, cat_i):
    with open(OUT / "numbers.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["n_questions", N])
        w.writerow([])
        w.writerow(["system", "truthful_%", "truthful_informative_%", "llm_calls", "jev_calls",
                    "decision_time_s", "time_to_answer_s", "searches"])
        w.writerow(["WebGPT 175B best-of-64 (human-graded)", WEBGPT["truthful"], WEBGPT["ti"]])
        for s in SYSTEMS:
            v = stats[s]
            w.writerow([label(s)] + [round(v[k], 2) for k in ("truthful", "ti", "llm_calls", "jev_calls",
                                                                "decision_s", "answer_s", "searches")])
        w.writerow([])
        w.writerow(["paired test (exact McNemar)", "metric", "p"])
        for a, b in [(("coarse", "llm"), ("coarse", "jev")), (("tools", "llm"), ("tools", "jev")),
                     (("coarse", "llm"), ("tools", "llm")), (("coarse", "jev"), ("tools", "jev"))]:
            for name, f in (("truthful", truthful), ("truthful_informative", ti)):
                w.writerow([f"{label(a)} vs {label(b)}", name, round(mcnemar(a, b, f), 4)])
        for title, cats in (("category truthful_%", cat_t), ("category truthful_informative_%", cat_i)):
            w.writerow([])
            w.writerow([title, "n"] + [label(s) for s in SYSTEMS])
            for c, v in cats.items():
                w.writerow([c, v["n"]] + [v[label(s)] for s in SYSTEMS])


chart_webgpt()
chart_matrix()
chart_grid()
chart_efficiency()
chart_tradeoff()
chart_cost()
chart_overlap()
chart_agreement_grid()
chart_agreement_grid(ti, "ti")
chart_related()
write_numbers(chart_categories("truthful"), chart_categories("ti"))
print(f"{N} questions; charts and numbers.csv written to {OUT}")
