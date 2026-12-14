"""Compare the adaptation of PPO agents in both directions of the ai4realnet_small shift.

``normal_to_shift``: trained on ``ai4realnet_small``, fine-tuned on ``ai4realnet_small_shift``;
``shift_to_normal``: the reverse. Both agents are trained from scratch with the same
recipe and settings (``configs/ai4realnet_small_directions.ini``).

    python scripts/power_grid/compare_shift_directions.py train --on normal   # and --on shift
    python scripts/power_grid/compare_shift_directions.py status              # steps reached
    python scripts/power_grid/compare_shift_directions.py evaluate            # vs do-nothing, best checkpoints
    python scripts/power_grid/compare_shift_directions.py kpi --direction both
    python scripts/power_grid/compare_shift_directions.py compare

``train --resume latest`` continues from the most advanced checkpoint (see
``hpc/slurm_directions.sh``); ``--set SECTION.KEY=VALUE`` overrides the configuration.

Outputs: reference agents in ``<models>/reference_{normal,shift}``, fine-tunings in
``<models>/<direction>_finetune``, KPIs in ``<out>/<direction>``, comparison in ``<out>``
(``--models`` / ``--out``, or ``[study]`` of the configuration).
"""
import argparse
import ast
import json
import logging
import os
import re
import zipfile

DEFAULT_CONFIG = "configs/ai4realnet_small_directions.ini"
DATASETS = {"normal": "ai4realnet_small", "shift": "ai4realnet_small_shift"}
# direction -> (dataset the agent is trained on, dataset it adapts to)
DIRECTIONS = {"normal_to_shift": ("normal", "shift"),
              "shift_to_normal": ("shift", "normal")}
MODELS = "trained_models/ai4realnet_small/directions"
OUT = "results/ai4realnet_small/directions"
COLORS = {"normal_to_shift": "#257de0", "shift_to_normal": "#f47230"}


def load(args) -> dict:
    """Configuration of ``--config`` with the ``--set`` overrides."""
    from domain_shift_kpis.utils import load_config

    config = load_config(args.config)
    for override in args.set:
        key, sep, value = override.partition("=")
        section, dot, name = key.partition(".")
        if not sep or not dot:
            raise SystemExit(f"--set expects SECTION.KEY=VALUE, got '{override}'")
        try:  # same parsing as the INI values
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            value = value.strip()
        config.setdefault(section, {})[name] = value
    # folders: command line, else [study] of the configuration, else the defaults
    study = config.get("study", {})
    if getattr(args, "models", None) is None:
        args.models = study.get("models", MODELS)
    if getattr(args, "out", None) is None:
        args.out = study.get("out", OUT)
    return config


def reference_path(models: str, dataset: str) -> str:
    return os.path.join(models, f"reference_{dataset}")


# --- 1. reference agents -------------------------------------------------------

def train_reference(args):
    from stable_baselines3.common.vec_env import DummyVecEnv

    from domain_shift_kpis.domains.power_grid import custom_agent, make_env
    from domain_shift_kpis.domains.power_grid.utils import make_agent_ai4realnet_small
    from domain_shift_kpis.utils import save_json

    config = load(args)
    env_cfg = dict(config["env"])
    seed = env_cfg.pop("seed", 1000)
    recipe = config["reference"]
    dataset = DATASETS[args.on]
    out = reference_path(args.models, args.on)
    os.makedirs(out, exist_ok=True)

    # n_envs seeds of the dataset, and another copy for the periodic evaluation
    n_envs = recipe.get("n_envs", 1)
    g2op_env, _ = make_env(dataset, seed=seed, **env_cfg)
    train_env = DummyVecEnv([lambda i=i: make_env(dataset, seed=seed + i, **env_cfg)[1] for i in range(n_envs)])
    eval_env = make_env(dataset, seed=seed + n_envs, **env_cfg)[1]

    builder_kwargs = {**config["agent"].get("builder_kwargs", {}), "tensorboard_log": os.path.join(out, "tensorboard")}
    agent = make_agent_ai4realnet_small(name=config["agent"].get("name", "PPO_SB3"),
                                        env=g2op_env, env_gym=train_env, **builder_kwargs)
    total = int(recipe["train_steps"])
    train_kwargs = {"train_steps": total,
                    "total_budget": total,
                    "lr_initial": recipe["lr_initial"],
                    "lr_final": recipe["lr_final"],
                    "ent_coef_initial": recipe["ent_coef_initial"],
                    "ent_coef_final": recipe["ent_coef_final"],
                    "save_freq": recipe["save_freq"],
                    "eval_freq": recipe["eval_freq"],
                    "n_eval_episodes": config["eval"].get("n_eval_episodes", 5),
                    "eval_env": eval_env,
                    "save_path": out}
    if args.resume:
        resume = latest_checkpoint(out) if args.resume == "latest" else args.resume
        if resume is None:
            logging.info("No checkpoint in %s: starting from scratch", out)
        else:
            done = num_timesteps(resume)
            if done >= total:
                logging.info("%s already has %d of the %d steps: nothing to do", resume, done, total)
                return
            # remaining steps; the schedules stay anchored to total_budget
            train_kwargs.update(train_steps=total - done, resume_path=resume,
                                vecnormalize_path=vecnormalize_of(resume))
            logging.info("Resuming from %s (%d steps done)", resume, done)

    save_json({"dataset": dataset, "config": args.config, "env": config["env"], "agent": config["agent"],
               "reference": recipe, "resume_path": train_kwargs.get("resume_path")},
              os.path.join(out, "train_config.json"))
    logging.info("Training on %s for %d steps (%d envs) -> %s", dataset, train_kwargs["train_steps"], n_envs, out)
    custom_agent.train(agent, train_env, **train_kwargs)
    logging.info("Saved %s and its vecnormalize.pkl", os.path.join(out, agent.name + ".zip"))


def num_timesteps(checkpoint: str) -> int:
    """Training steps stored in an SB3 checkpoint, without loading the model."""
    with zipfile.ZipFile(checkpoint) as archive:
        return int(json.loads(archive.read("data"))["num_timesteps"])


def vecnormalize_of(checkpoint: str, must_exist: bool = True) -> str:
    """Normalization statistics saved with ``checkpoint`` (final or periodic)."""
    folder, name = os.path.split(checkpoint)
    match = re.fullmatch(r"(.+)_(\d+)_steps\.zip", name)
    path = (os.path.join(folder, f"{match.group(1)}_vecnormalize_{match.group(2)}_steps.pkl") if match
            else os.path.join(folder, "vecnormalize.pkl"))
    if must_exist and not os.path.exists(path):
        raise SystemExit(f"No normalization statistics for {checkpoint} (expected {path})")
    return path


def latest_checkpoint(folder: str):
    """Most advanced checkpoint of ``folder`` (final model or periodic checkpoint), if any."""
    candidates = [os.path.join(folder, name) for name in os.listdir(folder)
                  if name.endswith(".zip") and "vecnormalize" not in name]
    return max(candidates, key=num_timesteps, default=None)


def status(args):
    """Steps reached by each reference agent and fine-tuning folder."""
    config = load(args)
    target = int(config["reference"]["train_steps"])
    name = config["agent"].get("name", "PPO_SB3")
    folders = [(f"reference_{d}", reference_path(args.models, d), target) for d in DATASETS]
    folders += [(f"{d}_finetune", os.path.join(args.models, f"{d}_finetune"), None) for d in DIRECTIONS]
    for label, folder, expected in folders:
        print(f"\n{label}  ({folder})")
        if not os.path.isdir(folder):
            print("  missing")
            continue
        final = os.path.join(folder, f"{name}.zip")
        steps = None
        if os.path.exists(final):
            steps = num_timesteps(final)
            verdict = "" if expected is None else ("  complete" if steps >= expected else
                                                   f"  INCOMPLETE: {steps / expected:.1%} of {expected:,}")
            print(f"  final model {name}.zip: {steps:,} steps{verdict}")
            print(f"  vecnormalize.pkl: {'yes' if os.path.exists(os.path.join(folder, 'vecnormalize.pkl')) else 'MISSING'}")
        else:
            print(f"  no final model {name}.zip")
        latest = latest_checkpoint(folder)
        if latest is not None and latest != final:
            print(f"  latest checkpoint {os.path.basename(latest)}: {num_timesteps(latest):,} steps")
        train_config = os.path.join(folder, "train_config.json")
        if os.path.exists(train_config):
            with open(train_config) as f:
                resumed = json.load(f).get("resume_path")
            if resumed:
                print(f"  last run resumed from {resumed}")
        for tag, values in last_scalars(os.path.join(folder, "tensorboard"),
                                        ("eval/mean_reward", "eval/mean_ep_length", "rollout/ep_rew_mean")).items():
            if steps is not None:
                # points past the final model were logged by a fine-tuning
                later = [point for point in values if point[0] > steps]
                values = [point for point in values if point[0] <= steps]
                if later:
                    print(f"  {tag}: {len(later)} points after the final model ignored (from a fine-tuning)")
                if not values:
                    continue
            tail = [v for _, v in values[-LAST_EVALS:]]
            print(f"  {tag}: last {values[-1][1]:.1f} at {values[-1][0]:,} steps, "
                  f"mean of the last {len(tail)} {sum(tail) / len(tail):.1f} (since {values[-len(tail)][0]:,}), "
                  f"best {max(v for _, v in values):.1f} ({len(values)} points)")


# evaluations averaged by `status`
LAST_EVALS = 10


def last_scalars(logdir: str, tags) -> dict:
    """``{tag: [(step, value), ...]}`` of the TensorBoard runs under ``logdir`` (empty without tensorboard)."""
    if not os.path.isdir(logdir):
        return {}
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        logging.warning("tensorboard is not installed: no evaluation curves")
        return {}
    logging.getLogger("tensorboard").setLevel(logging.WARNING)  # "Directory watcher advancing ..."
    scalars = {}
    runs = sorted({root for root, _, files in os.walk(logdir) if any("tfevents" in f for f in files)})
    for run in runs:  # resumed trainings write one run each, in order
        accumulator = EventAccumulator(run, size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in tags:
            if tag in accumulator.Tags().get("scalars", []):
                scalars.setdefault(tag, []).extend((e.step, e.value) for e in accumulator.Scalars(tag))
    # a resumed training logs some steps twice: keep the last value
    return {tag: sorted(dict(values).items()) for tag, values in scalars.items()}


# --- evaluation of the reference agents ------------------------------------------

class DoNothing:
    """Policy always playing action 0 (do-nothing in every action list of this repository)."""

    def predict(self, obs, deterministic=True):
        return 0, None


def evaluate_references(args):
    """do-nothing and checkpoints of both reference agents on the evaluation scenarios of both datasets.

    Checkpoints: the final model, ``best_model`` (best since the last resume), and the
    periodic checkpoints closest to the ``--top`` best TensorBoard evaluations. Each is
    evaluated with the normalization statistics saved with it (closest periodic ones
    for ``best_model``).
    """
    import tempfile

    import numpy as np

    from domain_shift_kpis.domains.power_grid import evaluate, make_agent, make_env_pair
    from domain_shift_kpis.utils import save_json

    config = load(args)
    eval_cfg = dict(config["eval"])
    if not (eval_cfg.get("fixed_scenarios") or eval_cfg.get("scenarios")):
        logging.warning("[eval] has no fixed scenarios: the rows are not evaluated on the same episodes")
    env_cfg = {**config["env"], "env_name": DATASETS["normal"], "shift_env_name": DATASETS["shift"], "shift": "dataset"}
    pair = make_env_pair(**env_cfg)
    envs = {"normal": pair.env, "shift": pair.env_shift}
    results, info = {}, {}

    def run(label, agent):
        results[label] = {d: evaluate(agent, env, **eval_cfg).to_dict() for d, env in envs.items()}
        logging.info("%s: %s", label, {d: round(r["mean_reward"], 1) for d, r in results[label].items()})

    nothing = type("Baseline", (), {"nn_model": DoNothing(), "vec_normalize": None})()
    baseline = "do-nothing"
    if env_cfg.get("heuristics") is not None:
        baseline = "heuristics only"
        run(baseline, nothing)  # the heuristics play, the agent always does nothing
        plain = make_env_pair(**{**env_cfg, "heuristics": None})
        results["do-nothing"] = {d: evaluate(nothing, env, **eval_cfg).to_dict()
                                 for d, env in (("normal", plain.env), ("shift", plain.env_shift))}
    else:
        run(baseline, nothing)

    agent_cfg = dict(config["agent"])
    agent_cfg["builder_kwargs"] = {**agent_cfg.get("builder_kwargs", {}), "tensorboard_log": tempfile.mkdtemp()}
    agent = make_agent(pair, eval_kwargs=eval_cfg, **agent_cfg)
    for dataset in DATASETS:
        folder = reference_path(args.models, dataset)
        for label, checkpoint, stats in candidate_checkpoints(folder, agent_cfg.get("name", "PPO_SB3"), args.top):
            agent.load(checkpoint)
            agent.model.vec_normalize = load_vecnormalize(stats)
            name = f"{dataset}-trained, {label}"
            info[name] = {"checkpoint": checkpoint, "vecnormalize": stats, "steps": num_timesteps(checkpoint)}
            run(name, agent.model)

    os.makedirs(args.out, exist_ok=True)
    save_json({"baseline": baseline, "eval": eval_cfg, "checkpoints": info, "results": results},
              os.path.join(args.out, "evaluation.json"))
    base = results[baseline]
    print(f"\n{'':42s}" + "".join(f"{DATASETS[d]:>34s}" for d in DATASETS))
    for label, by_dataset in results.items():
        cells = []
        for d in DATASETS:
            r = by_dataset[d]
            cell = f"{r['mean_reward']:7.1f} ({np.mean(r['episode_lengths']):5.0f} steps)"
            if label != baseline:
                diff = np.asarray(r["episode_rewards"]) - np.asarray(base[d]["episode_rewards"])
                cell += f" {diff.mean():+6.0f}±{diff.std(ddof=1) / np.sqrt(len(diff)):.0f}"
            cells.append(f"{cell:>34s}")
        print(f"{label:42s}" + "".join(cells))
    print(f"\nreward (mean survival); +x±se: difference with '{baseline}' on the same episodes")
    print(f"written {os.path.join(args.out, 'evaluation.json')}")


def candidate_checkpoints(folder: str, name: str, top: int):
    """``(label, checkpoint, vecnormalize)`` of the final model, best_model and the top TensorBoard evaluations."""
    final = os.path.join(folder, f"{name}.zip")
    if not os.path.exists(final):
        logging.warning("No final model in %s", folder)
        return []
    candidates = [("final", final, os.path.join(folder, "vecnormalize.pkl"))]
    periodic = {}
    for file in os.listdir(folder):
        match = re.fullmatch(rf"{re.escape(name)}_(\d+)_steps\.zip", file)
        if match:
            periodic[int(match.group(1))] = os.path.join(folder, file)
    best = os.path.join(folder, "best_model", "best_model.zip")
    if os.path.exists(best) and periodic:
        steps = num_timesteps(best)
        nearest = min(periodic, key=lambda n: abs(n - steps))
        candidates.append((f"best_model ({steps:,})", best, vecnormalize_of(periodic[nearest], False)))
    curve = last_scalars(os.path.join(folder, "tensorboard"), ("eval/mean_reward",)).get("eval/mean_reward", [])
    curve = [point for point in curve if point[0] <= num_timesteps(final)]
    chosen = set()
    for step, value in sorted(curve, key=lambda point: -point[1]):
        if len(chosen) >= top or not periodic:
            break
        nearest = min(periodic, key=lambda n: abs(n - step))
        if nearest not in chosen:
            chosen.add(nearest)
            candidates.append((f"{nearest:,} steps (TensorBoard {value:.0f})", periodic[nearest],
                               vecnormalize_of(periodic[nearest], False)))
    return candidates


def load_vecnormalize(path: str):
    """Observation normalization saved by training, ready for evaluation (``None`` if missing)."""
    import pickle

    from domain_shift_kpis.domains.power_grid.custom_agent import _register_selective_vecnormalize_for_unpickling

    if not os.path.exists(path):
        logging.warning("No normalization statistics %s: evaluated without normalization", path)
        return None
    _register_selective_vecnormalize_for_unpickling()
    with open(path, "rb") as f:
        stats = pickle.load(f)
    stats.training, stats.norm_reward = False, False
    return stats


# --- 2. KPI in each direction --------------------------------------------------

def direction_config(config: dict, direction: str, model_path: str, out_root: str, models: str) -> dict:
    """``config`` with the datasets, checkpoint and output folders of ``direction``."""
    trained_on, adapt_to = DIRECTIONS[direction]
    out = os.path.join(out_root, direction)
    config = {section: dict(values) for section, values in config.items() if section not in ("reference", "study")}
    config["env"].update(env_name=DATASETS[trained_on], shift_env_name=DATASETS[adapt_to], shift="dataset")
    config["run"].update(model_path=model_path, save_path=out)
    config["train"].update(load_path=model_path, save_path=os.path.join(models, f"{direction}_finetune"))
    config["agent"]["builder_kwargs"] = {**config["agent"].get("builder_kwargs", {}),
                                         "tensorboard_log": os.path.join(out, "tensorboard")}
    return config


def compute_kpi(args):
    from domain_shift_kpis.run import run

    config = load(args)
    if args.kpi:
        config["run"]["kpi"] = args.kpi
    directions = list(DIRECTIONS) if args.direction == "both" else [args.direction]
    for direction in directions:
        trained_on = DIRECTIONS[direction][0]
        model_path = os.path.join(reference_path(args.models, trained_on), f"{config['agent'].get('name', 'PPO_SB3')}.zip")
        if not os.path.exists(model_path):
            raise SystemExit(f"No reference agent at {model_path} for '{direction}': "
                             f"train it first with `train --on {trained_on}`")
        logging.info("%s (%s): %s -> %s, from %s", direction, config["run"]["kpi"],
                     *(DATASETS[d] for d in DIRECTIONS[direction]), model_path)
        results = run(direction_config(config, direction, model_path, args.out, args.models))
        logging.info("%s: %s", direction, results)


# --- 3. comparison -------------------------------------------------------------

def compare(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from domain_shift_kpis.utils import load_json, save_json

    load(args)
    evaluation_path = os.path.join(args.out, "evaluation.json")
    baseline = None
    if os.path.exists(evaluation_path):
        evaluation = load_json(evaluation_path)
        baseline = evaluation["results"].get(evaluation["baseline"])
    rows, histories = [], {}
    for direction in DIRECTIONS:
        folder = os.path.join(args.out, direction)
        path = os.path.join(folder, f"{args.kpi}_history.json")
        if not os.path.exists(path):
            logging.warning("No %s results for %s (%s)", args.kpi, direction, path)
            continue
        history = histories[direction] = load_json(path)
        metric = history["params"]["metric"]
        own = history["evaluations"]["original"][0][metric]
        before = history["evaluations"]["shift"][0][metric]
        config_path = os.path.join(folder, f"{args.kpi}_config.json")
        eval_cfg = load_json(config_path).get("eval", {}) if os.path.exists(config_path) else {}
        paired = bool(eval_cfg.get("fixed_scenarios") or eval_cfg.get("scenarios"))
        rows.append({"direction": direction,
                     "trained on": DATASETS[DIRECTIONS[direction][0]],
                     "adapts to": DATASETS[DIRECTIONS[direction][1]],
                     "own dataset": own,
                     "target (before)": before,
                     "target (after)": history["evaluations"]["shift"][-1][metric],
                     "initial drop": max(0.0, own - before),
                     "relative drop": max(0.0, own - before) / abs(own) if own else None,
                     **({"do-nothing on own": baseline[DIRECTIONS[direction][0]]["mean_reward"],
                         "do-nothing on target": baseline[DIRECTIONS[direction][1]]["mean_reward"]}
                        if baseline else {}),
                     "initial drop SE": paired_se(history, 0) if paired else "n/a (not fixed)",
                     "final drop SE": paired_se(history, -1) if paired else "n/a (not fixed)",
                     **load_json(os.path.join(folder, f"{args.kpi}_results.json"))})
    if not rows:
        raise SystemExit("Nothing to compare: run the `kpi` step first")

    print("\n" + "\n".join(f"{key:>20s}: " + "".join(f"{_fmt(row.get(key)):>25s}" for row in rows)
                           for key in rows[0]))
    save_json(rows, os.path.join(args.out, f"{args.kpi}_comparison.json"))

    # one panel per direction (different target datasets)
    fig, axes = plt.subplots(1, len(histories), figsize=(5.5 * len(histories), 4.2), squeeze=False)
    for ax, (direction, history) in zip(axes[0], histories.items()):
        metric = history["params"]["metric"]
        own = history["evaluations"]["original"][0][metric]
        color = COLORS[direction]
        # effective threshold (a relative one is resolved against the reference), else the parameter
        threshold = history.get("threshold", history["params"].get("acceptance_threshold"))
        if threshold is not None:
            ax.axhspan(own - threshold, own, color=color, alpha=0.10, lw=0,
                       label=f"within the acceptance threshold ({threshold:g})")
        ax.axhline(own, color=color, lw=1.2, ls="--", label="reference on its training dataset")
        ax.plot(history["steps"], [e[metric] for e in history["evaluations"]["shift"]], color=color, lw=2,
                marker="o", ms=4, label="on the target dataset, while fine-tuned")
        ax.set_title("trained on {}, adapts to {}".format(*DIRECTIONS[direction]), fontsize=11)
        ax.set_xlabel("fine-tuning steps on the target dataset")
        ax.set_ylabel(metric)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5")
        ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    path = os.path.join(args.out, f"{args.kpi}_directions.png")
    fig.savefig(path, dpi=150)
    print(f"\nwritten {path} and {os.path.join(args.out, f'{args.kpi}_comparison.json')}")


def paired_se(history: dict, index: int):
    """Standard error of own - target, episode by episode, at evaluation ``index`` of the target.

    Only meaningful when every evaluation runs the same scenarios (``fixed_scenarios``).
    """
    import numpy as np

    own = history["evaluations"]["original"][0].get("episode_rewards")
    target = history["evaluations"]["shift"][index].get("episode_rewards")
    if own is None or target is None or len(own) != len(target) or len(own) < 2:
        return None
    diff = np.asarray(own) - np.asarray(target)
    return float(diff.std(ddof=1) / np.sqrt(len(diff)))


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.3f}" if abs(value) < 10 else f"{value:.1f}"
    return str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=DEFAULT_CONFIG)
    common.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override a configuration value; can be repeated")
    common.add_argument("--models", default=None,
                        help=f"reference agents and fine-tuning checkpoints (default: [study] models, or {MODELS})")
    common.add_argument("--out", default=None, help=f"results (default: [study] out, or {OUT})")

    p = sub.add_parser("train", parents=[common], help="train the reference agent of one dataset from scratch")
    p.add_argument("--on", choices=list(DATASETS), required=True)
    p.add_argument("--resume", default=None,
                   help="checkpoint of an interrupted run to continue, or 'latest' for the most advanced "
                        "checkpoint of the reference folder (starts from scratch if there is none, "
                        "does nothing if the training is complete)")

    p = sub.add_parser("kpi", parents=[common], help="compute the KPI in one or both directions")
    p.add_argument("--direction", choices=[*DIRECTIONS, "both"], default="both")
    p.add_argument("--kpi", choices=["adaptation", "forgetting_rate"], default=None,
                   help="default: [run] kpi of the configuration")

    p = sub.add_parser("compare", parents=[common], help="table and figure of both directions")
    # adaptation_time: prefix of the result files written before the KPI was renamed
    p.add_argument("--kpi", choices=["adaptation", "adaptation_time", "forgetting_rate"], default="adaptation")

    p = sub.add_parser("status", parents=[common], help="training steps reached by each agent")

    p = sub.add_parser("evaluate", parents=[common],
                       help="do-nothing and the reference agents' checkpoints on the evaluation scenarios of both datasets")
    p.add_argument("--top", type=int, default=3,
                   help="also evaluate the periodic checkpoints of the TOP best TensorBoard evaluations")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    {"train": train_reference, "kpi": compute_kpi, "compare": compare, "status": status,
     "evaluate": evaluate_references}[args.step](args)


if __name__ == "__main__":
    main()
