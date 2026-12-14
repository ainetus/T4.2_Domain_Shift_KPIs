"""Evaluate a trained PPO agent on ai4realnet_small and on its shifted version.

No fine-tuning. Environments and agent are built as for the KPIs, from the
``[env]``, ``[agent]`` and ``[eval]`` sections of a configuration.

    python scripts/power_grid/evaluate_shift.py
    python scripts/power_grid/evaluate_shift.py --n-episodes 10 --shift-only
    python scripts/power_grid/evaluate_shift.py --model-path trained_models/.../PPO_SB3.zip --out results/...

Writes ``evaluation.json`` in ``--out``: rewards and lengths per environment, and the drop.
"""
import argparse
import logging
import os
import time

from domain_shift_kpis.domains import get_domain
from domain_shift_kpis.utils import load_config, save_json

DEFAULT_CONFIG = "configs/ai4realnet_small_adaptation_time.ini"


def build(config: dict, out: str):
    """Environment pair and agent described by ``config``."""
    domain = get_domain(config["run"].get("domain", "power_grid"))
    env_pair = domain.make_env_pair(**config.get("env", {}))
    agent_cfg = dict(config.get("agent", {}))
    # unused TensorBoard folder created by the builder
    agent_cfg["builder_kwargs"] = {**agent_cfg.get("builder_kwargs", {}),
                                   "tensorboard_log": os.path.join(out, "tensorboard")}
    agent = domain.make_agent(env_pair, eval_kwargs=config.get("eval", {}), **agent_cfg)
    return env_pair, agent


def summary(result) -> dict:
    lengths = result.episode_lengths or []
    return {"mean_reward": result.mean_reward,
            "std_reward": result.std_reward,
            "mean_episode_length": float(sum(lengths) / len(lengths)) if lengths else None,
            "episode_rewards": result.episode_rewards,
            "episode_lengths": lengths}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="configuration whose [env], [agent] and [eval] sections are used")
    parser.add_argument("--model-path", default=None, help="checkpoint (default: run.model_path of the config)")
    parser.add_argument("--n-episodes", type=int, default=None, help="default: eval.n_eval_episodes of the config")
    parser.add_argument("--shift-only", action="store_true",
                        help="skip the original environment (no performance drop then)")
    parser.add_argument("--out", default="results/ai4realnet_small/evaluation")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    config = load_config(args.config)
    model_path = args.model_path or config["run"]["model_path"]
    if args.n_episodes is not None:
        config.setdefault("eval", {})["n_eval_episodes"] = args.n_episodes
    os.makedirs(args.out, exist_ok=True)

    env_pair, agent = build(config, args.out)
    # also loads the vecnormalize.pkl next to the checkpoint, if any
    agent.load(model_path)
    logging.info("Loaded %s", model_path)

    envs = {"shift": env_pair.env_shift} if args.shift_only else {"original": env_pair.env,
                                                                  "shift": env_pair.env_shift}
    results = {}
    for name, env in envs.items():
        start = time.time()
        results[name] = summary(agent.evaluate(env))
        logging.info("%s: reward %.2f +- %.2f, survival %.0f steps (%.0f s)", name,
                     results[name]["mean_reward"], results[name]["std_reward"],
                     results[name]["mean_episode_length"], time.time() - start)

    report = {"model_path": model_path,
              "config": args.config,
              "env": config.get("env", {}),
              "eval": config.get("eval", {}),
              **results}
    if "original" in results:
        orig, shift = results["original"], results["shift"]
        report["performance_drop"] = max(0.0, orig["mean_reward"] - shift["mean_reward"])
        report["survival_drop"] = orig["mean_episode_length"] - shift["mean_episode_length"]

    path = os.path.join(args.out, "evaluation.json")
    save_json(report, path)

    print(f"\n{'':10s}{'reward':>18s}{'survival (steps)':>20s}")
    for name, res in results.items():
        print(f"{name:10s}{res['mean_reward']:>10.2f} +- {res['std_reward']:<6.2f}{res['mean_episode_length']:>16.0f}")
    if "performance_drop" in report:
        print(f"performance drop: {report['performance_drop']:.2f}   survival drop: {report['survival_drop']:.0f} steps")
    print(f"written to {path}")


if __name__ == "__main__":
    main()
