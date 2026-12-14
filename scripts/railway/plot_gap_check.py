"""Figures of the railway gap check: is a candidate shift worth measuring with the adaptation time KPI?

Data (see scripts/railway/gap_check.py): ``results/railway/gap_check`` (screening, 20 episodes
per domain) and ``results/railway/gap_check_100`` (baselines on the 100 KPI scenarios; the agents'
scores there are the first evaluation of each KPI run).

    python scripts/railway/plot_gap_check.py --out results/railway/figures

Writes ``gap_check_levels.png``, ``gap_check_agent_vs_baseline.png`` and ``gap_check_100.png``.
"""
import argparse
import json
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = "results/railway"
AGENTS = ["starterkit_seed0", "starterkit_seed1", "starterkit_seed2",
          "scratch_seed0", "scratch_seed1", "scratch_seed2"]

LABELS = {
    "scene_1": "Scene 1 (reference)",
    "scene_2": "Scene 2: other stations",
    "scene_3": "Scene 3: other stations",
    "scene_1_speeds": "Scene 1, mixed speeds",
    "scene_1_malf100": "Scene 1, 5x malfunctions",
    "scene_1_ll3": "Scene 1, 1 intermediate stop",
    "scene_1_20trains": "Scene 1, 20 trains",
    "zenodo_test00": "Zenodo Test_00 (3 eval maps)",
    "zenodo_test02": "Zenodo Test_02 (20 trains)",
    "random_30x30": "Random 30 x 30 maps (chosen)",
}
ORDER = ["scene_1", "scene_2", "scene_3", "scene_1_speeds", "scene_1_malf100", "scene_1_ll3",
         "scene_1_20trains", "zenodo_test00", "zenodo_test02", "random_30x30"]
#: KPI runs whose first evaluation gives the trained agents' score on the 100 scenarios
KPI_RUN = {"random_30x30": "random_30x30_c3", "scene_1_malf100": "scene_1_malf100_c3",
           "scene_1_20trains": "scene_1_20trains_c3"}

# 3 categorical colors + a neutral
AGENT_C, SP_C, CK_C, DN_C = "#257de0", "#f47230", "#00b894", "#9a9a9a"
TEXT, TEXT2, GRID, HILITE = "#191919", "#666666", "#e6e6e6", "#eaf2fc"
TOL = 0.05


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load():
    merged = json.load(open(f"{ROOT}/gap_check/gap_check_merged.json"))
    g20 = {d: {p: v["episode_rewards"] for p, v in merged[d]["policies"].items()} for d in merged}
    for d in g20:  # trained agents under their short names
        g20[d] = {k.replace("scene_1_", "").replace("/best", ""): v for k, v in g20[d].items()}
    g100 = {}
    for d in ["scene_1", "scene_1_malf100", "scene_1_20trains", "random_30x30"]:
        pol = json.load(open(f"{ROOT}/gap_check_100/{d}/gap_check.json"))[d]["policies"]
        g100[d] = {p: v["episode_rewards"] for p, v in pol.items()}
    for d, run in KPI_RUN.items():
        for a in AGENTS:
            folder = f"{ROOT}/adaptation_time/{run}/scene_1_{a}"
            name = "adaptation_history.json"
            if not os.path.exists(f"{folder}/{name}"):
                name = "adaptation_time_history.json"  # runs made before the KPI was renamed
            h = json.load(open(f"{folder}/{name}"))
            g100[d][a] = h["evaluations"]["shift"][0]["episode_rewards"]
            g100["scene_1"][a] = h["evaluations"]["original"][0]["episode_rewards"]
    return g20, g100


def loss(ref, dom, paired):
    """Score on the reference minus score on the domain, and its standard error."""
    d = st.mean(ref) - st.mean(dom)
    if paired:  # same scenario seeds on the same network: episode-by-episode difference
        diff = [a - b for a, b in zip(ref, dom)]
        return d, st.stdev(diff) / math.sqrt(len(diff))
    return d, math.sqrt(st.variance(ref) / len(ref) + st.variance(dom) / len(dom))


def source(g20, g100, d):
    """Episode scores of domain ``d`` and of its reference, from the 20-episode screening or, for the
    random maps (added after it), from the 100-episode check."""
    return (g100[d], g100["scene_1"], 100) if d == "random_30x30" else (g20[d], g20["scene_1"], 20)


def fig_levels(g20, g100, path):
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=200)
    style(ax)
    rows = list(reversed(ORDER))
    for y, d in enumerate(rows):
        pol, _, n = source(g20, g100, d)
        if d in ("scene_1", "random_30x30"):
            ax.axhspan(y - 0.45, y + 0.45, color=HILITE if d == "random_30x30" else "#f4f4f4", zorder=0)
        means = [st.mean(pol[a]) for a in AGENTS]
        ax.plot([min(means), max(means)], [y, y], color=AGENT_C, linewidth=2, solid_capstyle="round", zorder=2)
        ax.scatter([st.mean(means)], [y], s=55, color=AGENT_C, zorder=4, edgecolor="white", linewidth=1.5)
        ax.scatter([st.mean(pol["shortest_path"])], [y], marker="D", s=42, color=SP_C, zorder=3,
                   edgecolor="white", linewidth=1)
        ax.scatter([st.mean(pol["starterkit_checkpoint"])], [y], marker="s", s=40, color=CK_C, zorder=3,
                   edgecolor="white", linewidth=1)
        ax.scatter([st.mean(pol["do_nothing"])], [y], marker="o", s=40, facecolor="white", edgecolor=DN_C,
                   linewidth=1.5, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([LABELS[d] + (" *" if d == "random_30x30" else "") for d in rows], fontsize=10, color=TEXT)
    for t, d in zip(ax.get_yticklabels(), rows):
        if d in ("scene_1", "random_30x30"):
            t.set_fontweight("bold")
    ax.set_xlim(0, 0.8)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Normalised ECML 2026 score (0 to 1, 1 = every train on time)", color=TEXT2, fontsize=9.5)
    handles = [
        ax.plot([], [], color=AGENT_C, linewidth=2, marker="o", markersize=7, markeredgecolor="white")[0],
        ax.scatter([], [], marker="D", s=42, color=SP_C),
        ax.scatter([], [], marker="s", s=40, color=CK_C),
        ax.scatter([], [], marker="o", s=40, facecolor="white", edgecolor=DN_C, linewidth=1.5),
    ]
    fig.legend(handles, ["6 agents trained on scene 1: mean and range", "shortest path (no conflict handling)",
                         "starterkit checkpoint (not trained on scene 1)", "do nothing (no train departs)"],
               loc="upper left", bbox_to_anchor=(0.01, 0.94), ncol=2, frameon=False, fontsize=9,
               labelcolor=TEXT, handletextpad=0.4, columnspacing=1.5)
    fig.suptitle("Away from the scene 1 network, the trained agents lose their lead over the baselines",
                 x=0.015, y=0.985, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.015, 0.012, "Mean score over 20 held-out episodes per domain (results/railway/gap_check).\n"
             "* Random maps: 100 held-out episodes (gap_check_100 and the first evaluation of the KPI runs).",
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.885))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_agent_vs_baseline(g20, g100, path):
    fig, ax = plt.subplots(figsize=(10, 6.6), dpi=200)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    lo, hi = -0.27, 0.32
    ax.axvspan(-TOL, TOL, color="#f1f1f1", zorder=0)
    ax.text(0, lo + 0.095, "grey band: the baseline's\nscore is unchanged (+/- 0.05)", ha="center", va="bottom",
            fontsize=8.5, color=TEXT2)
    ax.plot([lo, hi], [lo, hi], color="#bbbbbb", linestyle="--", linewidth=1, zorder=1)
    ax.text(hi - 0.005, 0.125, "dashed line: the agents lose as much as\nthe baseline (the domain is just harder)",
            ha="right", va="center", fontsize=8.5, color=TEXT2)
    ax.axhline(TOL, color=TEXT2, linewidth=0.8, linestyle=":", zorder=1)
    ax.text(hi - 0.005, TOL + 0.006, "KPI tolerance 0.05", ha="right", va="bottom", fontsize=8.5, color=TEXT2)
    ax.axhline(0, color="#bbbbbb", linewidth=0.8)
    ax.axvline(0, color="#bbbbbb", linewidth=0.8)
    # label offset (dx, dy) in points, or (x, y) in data units with a leader line
    near = {"scene_2": (6, 8), "scene_3": (-6, 8), "scene_1_speeds": (6, 8), "scene_1_20trains": (6, 8),
            "zenodo_test00": (6, 8), "zenodo_test02": (6, 8)}
    far = {"random_30x30": (-0.012, 0.185, "right"), "scene_1_ll3": (0.125, 0.025, "left"),
           "scene_1_malf100": (0.17, -0.085, "left")}
    for d in ORDER[1:]:
        pol, ref, n = source(g20, g100, d)
        xs, se = loss(ref["shortest_path"], pol["shortest_path"], paired=False)
        ys = [st.mean(ref[a]) - st.mean(pol[a]) for a in AGENTS]
        y = st.mean(ys)
        chosen = d == "random_30x30"
        c = AGENT_C if chosen else "#4d4d4d"
        ax.plot([xs - se, xs + se], [y, y], color=c, linewidth=1, alpha=0.6, zorder=2)
        ax.plot([xs, xs], [min(ys), max(ys)], color=c, linewidth=2, solid_capstyle="round", zorder=2, alpha=0.9)
        ax.scatter([xs], [y], s=70 if chosen else 50, color=c, zorder=4, edgecolor="white", linewidth=1.5)
        text = LABELS[d].replace(" (chosen)", "\n(chosen shift, 100 episodes)")
        kw = dict(fontsize=9, color=TEXT, va="center", fontweight="bold" if chosen else "normal")
        if d in far:
            tx, ty, ha = far[d]
            ax.annotate(text, (xs, y), xytext=(tx, ty), textcoords="data", ha=ha,
                        arrowprops=dict(arrowstyle="-", color="#999999", linewidth=0.8,
                                        shrinkA=2, shrinkB=4), **kw)
        else:
            dx, dy = near[d]
            ax.annotate(text, (xs, y), xytext=(dx, dy), textcoords="offset points", ha="left" if dx > 0 else "right",
                        **{**kw, "va": "bottom"})
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo + 0.08, hi)
    ax.set_xlabel("Score lost by the shortest-path baseline (scene 1 minus domain): how much harder the domain is",
                  color=TEXT2, fontsize=9.5)
    ax.set_ylabel("Score lost by the 6 trained agents\n(mean, and range from best to worst)", color=TEXT2,
                  fontsize=9.5)
    ax.text(lo + 0.01, hi - 0.012, "A shift worth measuring (upper part of the grey band):\n"
            "the agents lose more than the tolerance,\nthe baseline does not", fontsize=9, color=AGENT_C,
            va="top", fontweight="bold")
    fig.suptitle("Random maps and an intermediate stop cost the agents 0.13; the baseline barely changes",
                 x=0.015, y=0.99, ha="left", fontsize=12.5, fontweight="bold", color=TEXT)
    fig.text(0.015, 0.012, "Losses from 20 held-out episodes per domain (gap_check); random maps from 100 "
             "(gap_check_100 and the KPI runs). Positive = worse than on scene 1.\n"
             "Thin horizontal bars: +/- 1 standard error of the baseline's loss.", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_100(g100, path):
    domains = ["random_30x30", "scene_1_malf100", "scene_1_20trains"]
    titles = {"random_30x30": "Random 30 x 30 maps (chosen shift)", "scene_1_malf100": "Scene 1, 5x malfunctions",
              "scene_1_20trains": "Scene 1, 20 trains"}
    policies = [("agents", "6 trained agents (mean, range)", AGENT_C, "o"),
                ("starterkit_checkpoint", "starterkit checkpoint (+/- 1 SE)", CK_C, "s"),
                ("shortest_path", "shortest path (+/- 1 SE)", SP_C, "D")]
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
    style(ax)
    ax.axvspan(-0.1, TOL, color="#f1f1f1", zorder=0)
    ax.axvline(TOL, color=TEXT2, linewidth=1, linestyle=":")
    ax.axvline(0, color="#bbbbbb", linewidth=0.8)
    ticks, labels, y = [], [], 0
    for d in reversed(domains):
        paired = d != "random_30x30"  # same network and seeds: compare episode by episode
        for key, name, color, marker in reversed(policies):
            if key == "agents":
                ls = [st.mean(g100["scene_1"][a]) - st.mean(g100[d][a]) for a in AGENTS]
                ax.plot([min(ls), max(ls)], [y, y], color=color, linewidth=2, solid_capstyle="round")
                x = st.mean(ls)
            else:
                x, se = loss(g100["scene_1"][key], g100[d][key], paired)
                ax.plot([x - se, x + se], [y, y], color=color, linewidth=1.5)
            ax.scatter([x], [y], marker=marker, s=48, color=color, edgecolor="white", linewidth=1.2, zorder=4)
            ax.text(0.262, y, f"{x:+.3f}", va="center", ha="right", fontsize=8.5, color=TEXT)
            ticks.append(y)
            labels.append(name)
            y += 1
        ax.text(-0.098, y - 0.25, titles[d], fontsize=10, fontweight="bold", color=TEXT, va="bottom")
        y += 1.1
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=9, color=TEXT)
    ax.set_xlim(-0.1, 0.265)
    ax.set_ylim(-0.7, y - 0.4)
    ax.text(TOL + 0.003, -0.55, "KPI tolerance 0.05", fontsize=8.5, color=TEXT2, va="bottom")
    ax.text(0.262, y - 0.75, "loss", ha="right", fontsize=8.5, color=TEXT2)
    ax.set_xlabel("Score lost compared with scene 1 (positive = worse), on the 100 held-out scenarios of the KPI",
                  color=TEXT2, fontsize=9.5)
    fig.suptitle("On random maps only the trained agents lose; with 20 trains, the baselines lose too",
                 x=0.015, y=0.99, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.015, 0.012, "Baselines: results/railway/gap_check_100 (SE of the episode-by-episode difference; "
             "random maps: unpaired, the networks differ). Agents: first evaluation of each KPI run.",
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.965))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=ROOT,
                        help="folder holding gap_check/, gap_check_100/ and adaptation_time/ "
                             "(old/results/v2/railway for the archived runs)")
    parser.add_argument("--out", default=None, help="default: <root>/figures")
    args = parser.parse_args()
    ROOT = args.root
    args.out = args.out or f"{ROOT}/figures"
    os.makedirs(args.out, exist_ok=True)
    g20, g100 = load()
    for name, make in (("gap_check_levels.png", lambda p: fig_levels(g20, g100, p)),
                       ("gap_check_agent_vs_baseline.png", lambda p: fig_agent_vs_baseline(g20, g100, p)),
                       ("gap_check_100.png", lambda p: fig_100(g100, p))):
        path = os.path.join(args.out, name)
        make(path)
        print(path)


if __name__ == "__main__":
    main()
