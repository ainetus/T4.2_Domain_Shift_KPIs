"""Compute a KPI from a configuration file.

    python -m domain_shift_kpis --config configs/case14_forgetting_rate.ini

The configuration has one section per step (see ``configs``):

- ``[run]``: ``kpi`` (a name of ``kpis.KPIS``), ``domain`` (a name of
  ``domains.DOMAINS`` or a module path), ``model_path`` and ``save_path``;
- ``[env]``: arguments of the domain's ``make_env_pair``;
- ``[agent]``: arguments of the domain's ``make_agent``;
- ``[train]`` / ``[eval]``: arguments of the agent's training / evaluation functions;
- ``[kpi]``: arguments of the KPI's ``compute``;
- ``[baselines]`` (optional, KPIs with a ``baselines`` argument such as ``generalization_gap``):
  arguments of the domain's ``make_baselines``, e.g. ``names = ["shortest_path", "do_nothing"]``.

Any value can be overridden from the command line, e.g. to run the same KPI on
several checkpoints: ``--set run.model_path=ckpt.pt --set run.save_path=out``.
"""
import argparse
import inspect
import logging
import os
from pprint import pprint
from typing import Any, Dict, Optional

from .domains import get_domain
from .kpis import get_kpi
from .utils.config import _parse, load_config
from .utils.serialization import save_json

logger = logging.getLogger(__name__)


def run(config: Dict[str, Dict[str, Any]]) -> dict:
    """Build the environments, the agent and the KPI described by ``config``, then compute the KPI."""
    run_cfg = config["run"]
    domain = get_domain(run_cfg["domain"])
    kpi_cls = get_kpi(run_cfg["kpi"])
    logger.info("Computing '%s' on domain '%s'", kpi_cls.name, run_cfg["domain"])

    env_pair = domain.make_env_pair(**config.get("env", {}))
    agent = domain.make_agent(env_pair,
                              train_kwargs=config.get("train", {}),
                              eval_kwargs=config.get("eval", {}),
                              **config.get("agent", {}))
    kpi_kwargs = {}
    if config.get("baselines"):
        if "baselines" not in inspect.signature(kpi_cls.__init__).parameters:
            raise ValueError(f"KPI '{kpi_cls.name}' does not use baselines; remove the [baselines] section")
        if not callable(getattr(domain, "make_baselines", None)):
            raise AttributeError(f"Domain '{run_cfg['domain']}' does not define make_baselines()")
        kpi_kwargs["baselines"] = domain.make_baselines(env_pair, eval_kwargs=config.get("eval", {}),
                                                        **config["baselines"])
    kpi = kpi_cls(agent=agent,
                  env=env_pair.env,
                  env_shift=env_pair.env_shift,
                  model_path=run_cfg.get("model_path"),
                  **kpi_kwargs)
    save_path = run_cfg.get("save_path")
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        # the configuration actually used (overrides included), next to the results
        save_json(config, os.path.join(save_path, f"{kpi_cls.name}_config.json"))
    return kpi.compute(save_path=save_path, **config.get("kpi", {}))


def main(argv: Optional[list] = None) -> dict:
    parser = argparse.ArgumentParser(description="Compute a domain shift KPI")
    parser.add_argument("--config", required=True, help="path to the INI configuration file")
    parser.add_argument("--log_file", default=None, help="also write the logs to this file")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override a configuration value, e.g. --set run.model_path=ckpt.pt "
                             "(VALUE parsed like the INI values); can be repeated")
    args = parser.parse_args(argv)

    handlers = [logging.StreamHandler()]
    if args.log_file:
        handlers.append(logging.FileHandler(args.log_file, mode="w"))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")

    config = load_config(args.config)
    for override in args.set:
        key, sep, value = override.partition("=")
        section, dot, name = key.partition(".")
        if not sep or not dot or not section or not name:
            parser.error(f"--set expects SECTION.KEY=VALUE, got '{override}'")
        config.setdefault(section, {})[name] = _parse(value)
    results = run(config)
    pprint(results)
    return results


if __name__ == "__main__":
    main()
