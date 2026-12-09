"""Render the reference and shifted railway environments (Flatland's own renderer) into one figure.

Each panel: a held-out scenario at the step with the most trains on the network (shortest-path baseline).

    conda activate ds_railway
    python scripts/railway/render_environments.py --out results/railway/figures
    python scripts/railway/render_environments.py --config configs/railway_adaptation_time_random.ini \
        --n-shift 3 --out results/railway/figures

Writes one PNG per scenario (``reference_<seed>.png``, ``shift_<seed>.png``) and the composite
``flatland_environments.png``.
"""
import argparse
import logging
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from domain_shift_kpis.domains.railway import baseline_act_many, make_env_pair  # noqa: E402
from domain_shift_kpis.utils.config import load_config  # noqa: E402


def busiest_step(scenarios, seed, max_fraction=0.6):
    """Step (within the first ``max_fraction`` of the episode) with the most trains on the network."""
    env, obs = scenarios.make(seed, "eval")
    act = baseline_act_many("shortest_path")()
    handles = list(env.get_agent_handles())
    best, best_count = 0, -1
    for step in range(int(env._max_episode_steps * max_fraction)):
        count = sum(agent.position is not None for agent in env.agents)
        if count > best_count:
            best, best_count = step, count
        obs, _, dones, _ = env.step(act(env, handles, [obs[h] for h in handles]))
        if dones["__all__"]:
            break
    return best, best_count


def render(scenarios, seed, step, pixels_per_cell):
    """Replay scenario ``seed`` up to ``step`` and return the rendered image and the environment."""
    from flatland.utils.rendertools import AgentRenderVariant, RenderTool

    env, obs = scenarios.make(seed, "eval")
    act = baseline_act_many("shortest_path")()
    handles = list(env.get_agent_handles())
    for _ in range(step):
        obs, _, _, _ = env.step(act(env, handles, [obs[h] for h in handles]))
    tool = RenderTool(env, gl="PILSVG", agent_render_variant=AgentRenderVariant.ONE_STEP_BEHIND,
                      show_debug=False, screen_width=env.width * pixels_per_cell,
                      screen_height=env.height * pixels_per_cell)
    tool.render_env(show=False, show_observations=False, show_predictions=False, show_rowcols=False)
    return Image.fromarray(tool.get_image()).convert("RGB"), env


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/railway_adaptation_time_random.ini",
                        help="KPI configuration whose [env] section defines the reference and the shift")
    parser.add_argument("--n-shift", type=int, default=3, help="shifted scenarios to show")
    parser.add_argument("--reference-label", default="Reference: ECML 2026 network, scene 1")
    parser.add_argument("--shift-label", default="Shift A: random 30 x 30 maps")
    parser.add_argument("--out", default="results/railway/figures")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    logging.disable(logging.INFO)
    os.makedirs(args.out, exist_ok=True)

    env_kwargs = dict(load_config(args.config)["env"])
    env_kwargs["n_eval_episodes"] = max(1, args.n_shift)
    pair = make_env_pair(**env_kwargs)

    panels = []
    for name, scenarios, seeds, ppc in (("reference", pair.env, pair.env.eval_seeds[:1], 12),
                                        ("shift", pair.env_shift, pair.env_shift.eval_seeds[:args.n_shift], 24)):
        for seed in seeds:
            step, n_on_map = busiest_step(scenarios, seed)
            image, env = render(scenarios, seed, step, ppc)
            path = os.path.join(args.out, f"{name}_{seed}.png")
            image.save(path)
            trains = [agent.position for agent in env.agents if agent.position is not None]
            panels.append({"name": name, "seed": seed, "image": image, "step": step, "on_map": n_on_map,
                           "trains": trains,
                           "n_trains": env.get_num_agents(), "width": env.width, "height": env.height,
                           "ppc": image.width / env.width})  # the renderer may shrink the requested size
            print(f"{path}: {env.width} x {env.height} cells, {env.get_num_agents()} trains, "
                  f"step {step} ({n_on_map} on the network)")

    reference = [p for p in panels if p["name"] == "reference"]
    shifts = [p for p in panels if p["name"] == "shift"]
    ref = reference[0]
    n = max(1, len(shifts))
    width = 4.2 * n
    # one shifted map at the reference's scale, beside the reference map
    side_cells = shifts[0]["width"] + 14 if shifts else 0
    ref_width = width * ref["width"] / (ref["width"] + side_cells)
    top_height = ref_width * ref["height"] / ref["width"] + 0.5
    bottom_height = width / n + 0.9
    fig = plt.figure(figsize=(width, top_height + bottom_height), dpi=150)
    top, bottom = fig.subfigures(2, 1, height_ratios=[top_height, bottom_height], hspace=0.0)

    def circle_trains(ax, panel, radius):
        for row, col in panel["trains"]:
            ax.add_patch(Circle(((col + 0.5) * panel["ppc"], (row + 0.5) * panel["ppc"]), radius * panel["ppc"],
                                fill=False, edgecolor="#1f4e9c", linewidth=1.6))

    top.subplots_adjust(left=0.0, right=1.0, top=0.95, bottom=0.0, wspace=0.0)
    bottom.subplots_adjust(left=0.0, right=1.0, top=0.84, bottom=0.0, wspace=0.05)
    if shifts:
        ax, side = top.subplots(1, 2, gridspec_kw={"width_ratios": [ref["width"], side_cells]})
    else:
        ax, side = top.subplots(), None
    ax.imshow(ref["image"])
    circle_trains(ax, ref, 2.5)
    ax.set_title(f"{args.reference_label}: {ref['width']} x {ref['height']} cells, {ref['n_trains']} trains "
                 f"({len(ref['trains'])} on the network, circled; held-out scenario {ref['seed']}, step "
                 f"{ref['step']})", fontsize=10, loc="left")
    if side is not None:
        ppc = ref["ppc"]
        shift = shifts[0]
        side_px = shift["width"] * ppc
        x0, y0 = 7 * ppc, 14 * ppc
        side.set_xlim(0, side_cells * ppc)
        side.set_ylim(ref["image"].height, 0)
        side.set_aspect("equal")
        side.imshow(shift["image"].resize((int(side_px), int(shift["height"] * ppc))),
                    extent=(x0, x0 + side_px, y0 + shift["height"] * ppc, y0))
        side.add_patch(Rectangle((x0, y0), side_px, shift["height"] * ppc, fill=False, edgecolor="#b2182b",
                                 linewidth=1.6))
        side.text(x0 + side_px / 2, y0 - 2 * ppc, "Scale", color="#b2182b", ha="center", va="bottom",
                  fontsize=8.5, fontweight="bold")
        side.text(x0 + side_px / 2, y0 + shift["height"] * ppc + 3 * ppc,
                  f"one random map\n({shift['width']} x {shift['height']} cells)\nat the same scale\n\n"
                  "a separate network,\nnot a part of scene 1",
                  color="#b2182b", ha="center", va="top", fontsize=7.5)
        side.axis("off")
    ax.axis("off")
    if shifts:
        axes = bottom.subplots(1, n, squeeze=False)[0]
        for ax, panel in zip(axes, shifts):
            ax.imshow(panel["image"])
            circle_trains(ax, panel, 1.4)
            ax.set_title(f"map {panel['seed']}: {len(panel['trains'])} of {panel['n_trains']} trains running, "
                         f"step {panel['step']}", fontsize=8.5)
            ax.axis("off")
        bottom.suptitle(f"{args.shift_label}: a new map per scenario (enlarged, trains circled)",
                        x=0.01, ha="left", fontsize=10)
    path = os.path.join(args.out, "flatland_environments.png")
    fig.savefig(path, bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
