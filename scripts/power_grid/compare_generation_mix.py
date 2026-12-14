"""Compare the production of the reference and shifted power grid environments, by generator type.

Distributions of the total production per type over all steps and chronics, one panel per type,
plus the mean production (energy mix).

    conda activate T2.1
    python scripts/power_grid/compare_generation_mix.py \
        --reference ~/data_grid2op/ai4realnet_small --shift ~/data_grid2op/ai4realnet_small_shift \
        --out results/power_grid/generation_mix

Generator types come from ``--types-from`` (default: the large grid's ``prods_charac.csv``).
Writes ``generation_mix.png`` and ``generation_mix_summary.json``.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TYPES = ["thermal", "wind", "hydro", "nuclear", "solar"]
COLORS = {"reference": "#257de0", "shift": "#f47230"}  # categorical slots 1 and 2
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def production_by_type(env_dir, exclude, types_from):
    """Total production (MW) per generator type at every step of every scenario of ``env_dir``."""
    charac = pd.read_csv(types_from)
    gen_type = dict(zip(charac["name"], charac["type"]))
    frames, loads = [], []
    for chronic in sorted(os.listdir(os.path.join(env_dir, "chronics"))):
        folder = os.path.join(env_dir, "chronics", chronic)
        if chronic in exclude or not os.path.isdir(folder):
            continue
        prod = pd.read_csv(os.path.join(folder, "prod_p.csv.bz2"), sep=";")
        by_type = prod.T.groupby(prod.columns.map(gen_type)).sum().T
        by_type["chronic"] = chronic
        frames.append(by_type)
        loads.append(pd.read_csv(os.path.join(folder, "load_p.csv.bz2"), sep=";").sum(axis=1))
    return pd.concat(frames, ignore_index=True), pd.concat(loads, ignore_index=True)


def summary(series):
    return {"mean": float(series.mean()), "median": float(series.median()),
            "p05": float(series.quantile(0.05)), "p95": float(series.quantile(0.95)),
            "max": float(series.max()), "share_of_steps_at_zero": float((series < 1e-6).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", default=os.path.expanduser("~/data_grid2op/ai4realnet_small"))
    parser.add_argument("--shift", default=os.path.expanduser("~/data_grid2op/ai4realnet_small_shift"))
    parser.add_argument("--exclude", nargs="*", default=["chronic_example"],
                        help="scenarios left out (chronic_example is a template, identical in both environments)")
    parser.add_argument("--types-from", default=os.path.expanduser("~/data_grid2op/ai4realnet_large/prods_charac.csv"),
                        help="prods_charac.csv giving each generator's type")
    parser.add_argument("--out", default="results/power_grid/generation_mix")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data, load = {}, {}
    for name, path in (("reference", args.reference), ("shift", args.shift)):
        data[name], load[name] = production_by_type(path, set(args.exclude), args.types_from)
    n_scenarios = data["reference"]["chronic"].nunique()

    result = {"reference": args.reference, "shift": args.shift, "excluded": args.exclude, "types_from": args.types_from,
              "n_scenarios": n_scenarios, "n_steps": len(data["reference"]),
              "load": {k: summary(v) for k, v in load.items()},
              "by_type": {t: {k: summary(data[k][t]) for k in data} for t in TYPES}}
    with open(os.path.join(args.out, "generation_mix_summary.json"), "w") as f:
        json.dump(result, f, indent=2)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.titlecolor": TEXT})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    labels = {"reference": "reference (ai4realnet_small)", "shift": "shifted (ai4realnet_small_shift)"}
    for ax, t in zip(axes.flat, TYPES):
        hi = max(data["reference"][t].max(), data["shift"][t].max())
        bins = np.linspace(0, hi * 1.02 + 1e-9, 41)
        for k in ("reference", "shift"):
            weights = np.full(len(data[k]), 100.0 / len(data[k]))
            ax.hist(data[k][t], bins=bins, weights=weights, histtype="stepfilled", color=COLORS[k], alpha=0.18)
            ax.hist(data[k][t], bins=bins, weights=weights, histtype="step", color=COLORS[k], linewidth=1.6,
                    label=labels[k])
        m_ref, m_sh = data["reference"][t].mean(), data["shift"][t].mean()
        change = 100 * (m_sh / m_ref - 1)
        ax.set_title(f"{t.capitalize()}: mean {m_ref:.0f} MW → {m_sh:.0f} MW ({change:+.0f} %)",
                     loc="left", fontsize=9.5, fontweight="bold" if t == "wind" else "normal")
        ax.set_xlabel(f"total {t} production (MW)")
        ax.set_ylabel("share of time steps (%)")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if (data["shift"][t] < 1e-6).mean() > 0.5:  # a spike at 0 would hide the other distribution
            ax.set_yscale("log")
            ax.set_ylabel("share of time steps (%, log scale)")

    ax = axes.flat[-1]  # energy mix
    x = np.arange(len(TYPES))
    for i, k in enumerate(("reference", "shift")):
        means = [data[k][t].mean() for t in TYPES]
        ax.bar(x + (i - 0.5) * 0.38, means, width=0.36, color=COLORS[k], label=labels[k],
               edgecolor="white", linewidth=1)
    ax.set_xticks(x, [t.capitalize() for t in TYPES])
    ax.set_ylabel("mean production (MW)")
    ax.set_title(f"Mean production by type; total load {load['reference'].mean():.0f} → "
                 f"{load['shift'].mean():.0f} MW", loc="left", fontsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=2, frameon=False)
    change = {t: 100 * (data["shift"][t].mean() / data["reference"][t].mean() - 1) for t in TYPES}
    others = max(abs(change[t]) for t in TYPES if t != "wind")
    fig.suptitle(f"Generation by type: wind falls by {-change['wind']:.0f} % in the shifted environment; "
                 f"the other types change by {others:.0f} % at most",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.01, 0.005, f"Totals per 5-minute step, all generators of a type summed; {n_scenarios} scenarios x "
             f"{len(data['reference']) // n_scenarios} steps per environment"
             f" ({', '.join(args.exclude)} left out). Generator types from the ai4realnet_large grid.",
             fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.925))
    path = os.path.join(args.out, "generation_mix.png")
    fig.savefig(path, dpi=160)
    print(path)

    # box plots, wind first
    order = ["wind"] + [t for t in TYPES if t != "wind"]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    width, gap = 0.34, 0.04
    for i, k in enumerate(("reference", "shift")):
        pos = np.arange(len(order)) + (i - 0.5) * (width + gap)
        ax.boxplot([data[k][t].values for t in order], positions=pos, widths=width, whis=(5, 95),
                   showfliers=False, showmeans=True, patch_artist=True,
                   boxprops={"facecolor": COLORS[k], "edgecolor": COLORS[k], "alpha": 0.35},
                   medianprops={"color": TEXT, "linewidth": 1.6},
                   whiskerprops={"color": COLORS[k], "linewidth": 1.4},
                   capprops={"color": COLORS[k], "linewidth": 1.4},
                   meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": TEXT,
                              "markersize": 5})
    top = max(data[k][t].quantile(0.95) for k in data for t in order)
    for j, t in enumerate(order):
        ch = change[t]
        ax.text(j, top * 1.06, f"mean {data['reference'][t].mean():.0f} → {data['shift'][t].mean():.0f} MW\n"
                f"({'0' if abs(ch) < 0.5 else format(ch, '+.0f')} %)", ha="center", va="bottom", fontsize=8.5, color=TEXT,
                fontweight="bold" if t == "wind" else "normal")
    ax.set_xticks(np.arange(len(order)), [t.capitalize() for t in order])
    ax.set_ylim(0, top * 1.22)
    ax.set_ylabel("total production of the type, per 5-minute step (MW)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    legend = [plt.Rectangle((0, 0), 1, 1, facecolor=COLORS[k], edgecolor=COLORS[k], alpha=0.35, label=labels[k])
              for k in ("reference", "shift")]
    legend.append(plt.Line2D([], [], marker="D", color="none", markerfacecolor="white", markeredgecolor=TEXT,
                             label="mean"))
    legend.append(plt.Line2D([], [], color=TEXT, linewidth=1.6, label="median"))
    ax.legend(handles=legend, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"Wind falls by {-change['wind']:.0f} % in the shifted environment; "
                 f"the other types change by {others:.0f} % at most",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.01, 0.01, f"Box: 25th-75th percentile; whiskers: 5th-95th percentile. {n_scenarios} scenarios x "
             f"{len(data['reference']) // n_scenarios} steps per environment ({', '.join(args.exclude)} left out); "
             "generator types from the ai4realnet_large grid.", fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = os.path.join(args.out, "generation_mix_boxplot.png")
    fig.savefig(path, dpi=160)
    print(path)
    for t in TYPES:
        r, s = result["by_type"][t]["reference"], result["by_type"][t]["shift"]
        print(f"{t:8s} mean {r['mean']:7.1f} -> {s['mean']:7.1f} MW   p95 {r['p95']:7.1f} -> {s['p95']:7.1f}")


if __name__ == "__main__":
    main()
