"""Domain shift KPIs of a power grid agent, ai4realnet_small -> ai4realnet_small_shift.

The agent comes from a module following ``submission/powergrid_agent.py`` (copy it and
replace the default agent by yours). It should be trained on ai4realnet_small.

    # quick check that the agent plugs in (a few minutes)
    python scripts/power_grid/run_domain_shift.py --agent submission/powergrid_agent.py --quick
    # full experiment
    python scripts/power_grid/run_domain_shift.py --agent path/to/my_agent.py --model-path path/to/checkpoint \\
        --name my_agent

KPIs: ``adaptation`` (KPI-DF-052, DF-057 and the forgetting) and ``forgetting_rate`` (KPI-DF-090), with the
settings of ``configs/ai4realnet_small_{adaptation_time,forgetting_rate}.ini``. Results:
``<out>/<name>/<kpi>_{results,history,config}.json``, fine-tuning checkpoints in
``<out>/<name>/checkpoints_<kpi>`` and ``<out>/<name>/summary.json``.
"""
import argparse
import importlib.util
import logging
import os
import sys

CONFIGS = {
    "adaptation": "configs/ai4realnet_small_adaptation_time.ini",
    "forgetting_rate": "configs/ai4realnet_small_forgetting_rate.ini",
}


def agent_module(agent: str) -> str:
    """Dotted name of ``agent``, a dotted module name or a ``.py`` file (made importable)."""
    if not agent.endswith(".py"):
        return agent
    path = os.path.abspath(agent)
    if not os.path.exists(path):
        raise SystemExit(f"No agent file {path}")
    folder, name = os.path.split(path)
    sys.path.insert(0, folder)
    name = name[:-3]
    if importlib.util.find_spec(name) is None:
        raise SystemExit(f"Cannot import {path}")
    return name


def kpi_config(kpi: str, args) -> dict:
    from domain_shift_kpis.utils import load_config
    from domain_shift_kpis.utils.config import _parse

    config = load_config(CONFIGS[kpi])
    out = os.path.join(args.out, args.name)
    config["run"].update(model_path=args.model_path, save_path=out)
    config["agent"] = {"name": config["agent"].get("name", "PPO_SB3"), "module": agent_module(args.agent)}
    # load_path: only to start the fine-tuning from the vecnormalize.pkl next to the checkpoint
    config["train"].update(save_path=os.path.join(out, f"checkpoints_{kpi}"), load_path=args.model_path)
    if args.quick:
        config["eval"]["n_eval_episodes"] = 2
        config["kpi"].update(train_steps=200, fine_tune_budget=400)
        config["train"]["eval_freq"] = 10**6  # no evaluation callback
    for override in args.set:
        key, _, value = override.partition("=")
        section, _, name = key.partition(".")
        config.setdefault(section, {})[name] = _parse(value)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", default="submission/powergrid_agent.py",
                        help="module of the agent: a .py file or a dotted module name")
    parser.add_argument("--model-path", default=None,
                        help="checkpoint given to the agent's load() before each KPI (default: the agent as built)")
    parser.add_argument("--name", default=None, help="results folder of this agent (default: the module name)")
    parser.add_argument("--kpis", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--out", default="results/ai4realnet_small/domain_shift")
    parser.add_argument("--quick", action="store_true", help="2 evaluation episodes and 400 fine-tuning steps")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override a configuration value, e.g. kpi.fine_tune_budget=500000")
    args = parser.parse_args()
    args.name = args.name or os.path.splitext(os.path.basename(args.agent))[0].split(".")[-1]
    if args.quick:
        args.name += "_quick"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    from domain_shift_kpis.run import run
    from domain_shift_kpis.utils import save_json

    summary = {}
    for kpi in args.kpis:
        logging.info("=== %s", kpi)
        summary[kpi] = run(kpi_config(kpi, args))
        save_json(summary, os.path.join(args.out, args.name, "summary.json"))

    print()
    for kpi, results in summary.items():
        print(f"{kpi:16s} " + ", ".join(
            f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in results.items()))
    print(f"\nwritten {os.path.join(args.out, args.name)}")


if __name__ == "__main__":
    main()
