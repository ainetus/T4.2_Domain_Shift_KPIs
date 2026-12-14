"""Domain shift KPIs of a railway agent on the shifted distributions of the project.

The agent comes from a module following ``submission/railway_agent.py`` (copy it and
replace the default agent by yours). It should be trained on the reference distribution:
ECML 2026 scene_1, 10 trains, no intermediate stop.

    conda activate ds_railway
    # quick check that the agent plugs in (a few minutes)
    python scripts/railway/run_domain_shift.py --agent submission/railway_agent.py --quick
    # full experiment (hours per shift and KPI: use --shifts to split it into jobs)
    python scripts/railway/run_domain_shift.py --agent path/to/my_agent.py --model-path path/to/checkpoint \\
        --name my_agent

Shifts (configs/railway_adaptation_time*.ini):

- ``scene_2``: other lines of the same topology (one station shared with scene_1);
- ``random_30x30``: random 30 x 30 maps (generation parameters of Zenodo Test_00);
- ``traffic_20_trains``: scene_1 with 20 trains instead of 10;
- ``disruptions_malf100``: scene_1 with 5x more malfunctions.

KPIs: ``adaptation`` (KPI-DF-052, DF-057 and the forgetting) and ``forgetting_rate`` (KPI-DF-090). Results:
``<out>/<name>/<shift>/<kpi>_{results,history,config}.json`` and ``<out>/<name>/summary.json``.
"""
import argparse
import importlib.util
import logging
import os
import sys

SHIFTS = {
    "scene_2": "configs/railway_adaptation_time.ini",
    "random_30x30": "configs/railway_adaptation_time_random.ini",
    "traffic_20_trains": "configs/railway_adaptation_time_traffic.ini",
    "disruptions_malf100": "configs/railway_adaptation_time_disruptions.ini",
}
KPIS = ("adaptation", "forgetting_rate")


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


def shift_config(shift: str, kpi: str, args) -> dict:
    from domain_shift_kpis.utils import load_config
    from domain_shift_kpis.utils.config import _parse

    config = load_config(SHIFTS[shift])
    config["run"].update(kpi=kpi, model_path=args.model_path,
                         save_path=os.path.join(args.out, args.name, shift))
    config["agent"] = {"module": agent_module(args.agent)}
    if kpi == "forgetting_rate":
        config["kpi"].pop("consecutive", None)  # adaptation time only
    if args.quick:
        config["env"]["n_eval_episodes"] = 2
        config["kpi"].update(train_steps=200, fine_tune_budget=400)
    for override in args.set:
        key, _, value = override.partition("=")
        section, _, name = key.partition(".")
        config.setdefault(section, {})[name] = _parse(value)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", default="submission/railway_agent.py",
                        help="module of the agent: a .py file or a dotted module name")
    parser.add_argument("--model-path", default=None,
                        help="checkpoint given to the agent's load() before each KPI (default: the agent as built)")
    parser.add_argument("--name", default=None, help="results folder of this agent (default: the module name)")
    parser.add_argument("--shifts", nargs="+", choices=list(SHIFTS), default=list(SHIFTS))
    parser.add_argument("--kpis", nargs="+", choices=KPIS, default=list(KPIS))
    parser.add_argument("--out", default="results/railway/domain_shift")
    parser.add_argument("--quick", action="store_true", help="2 evaluation episodes and 400 fine-tuning steps")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override a value of the shift configurations, e.g. kpi.fine_tune_budget=500000")
    args = parser.parse_args()
    args.name = args.name or os.path.splitext(os.path.basename(args.agent))[0].split(".")[-1]
    if args.quick:
        args.name += "_quick"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    from domain_shift_kpis.run import run
    from domain_shift_kpis.utils import save_json

    summary = {}
    for shift in args.shifts:
        for kpi in args.kpis:
            logging.info("=== %s, %s", shift, kpi)
            summary.setdefault(shift, {})[kpi] = run(shift_config(shift, kpi, args))
            save_json(summary, os.path.join(args.out, args.name, "summary.json"))

    print()
    for shift, by_kpi in summary.items():
        for kpi, results in by_kpi.items():
            print(f"{shift:22s} {kpi:16s} " + ", ".join(
                f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in results.items()))
    print(f"\nwritten {os.path.join(args.out, args.name)}")


if __name__ == "__main__":
    main()
