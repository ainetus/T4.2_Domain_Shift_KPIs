import json
import sys
import types

import pytest

from domain_shift_kpis.core import EnvPair
from domain_shift_kpis.run import main

from fakes import FakeEnv, ScriptedAgent


def test_runner_with_external_domain(tmp_path, monkeypatch):
    """A domain given as a module path is used through the same contract as the built-in ones."""
    received = {}
    domain = types.ModuleType("fake_ds_domain")

    def make_env_pair(**kwargs):
        received["env"] = kwargs
        return EnvPair(FakeEnv("original"), FakeEnv("shift"))

    def make_agent(env_pair, train_kwargs=None, eval_kwargs=None, **kwargs):
        received["agent"] = (kwargs, train_kwargs, eval_kwargs)
        return ScriptedAgent({"original": lambda steps: 300. - steps / 100.,
                              "shift": lambda steps: 100. if steps < 5000 else 250.})

    domain.make_env_pair, domain.make_agent = make_env_pair, make_agent
    monkeypatch.setitem(sys.modules, "fake_ds_domain", domain)

    config = tmp_path / "config.ini"
    config.write_text(f"""
[run]
kpi = forgetting_rate
domain = fake_ds_domain
model_path = ckpt.zip
save_path = {tmp_path / "results"}

[env]
env_name = case
seed = 1

[agent]
name = PPO_SB3

[kpi]
fine_tune_budget = 10000
train_steps = 1000
acceptance_threshold = 100.

[train]
lr = 1e-5

[eval]
n_eval_episodes = 2
""")
    results = main(["--config", str(config)])

    assert received == {"env": {"env_name": "case", "seed": 1},
                        "agent": ({"name": "PPO_SB3"}, {"lr": 1e-5}, {"n_eval_episodes": 2})}
    assert results["fine_tune_steps"] == 5000
    saved = json.loads((tmp_path / "results" / "forgetting_rate_results.json").read_text())
    assert saved == results


def test_runner_set_overrides(tmp_path, monkeypatch):
    """--set SECTION.KEY=VALUE overrides (or adds) configuration values, parsed like the INI ones."""
    import pytest
    received = {}
    domain = types.ModuleType("fake_ds_domain_set")

    def make_env_pair(**kwargs):
        received["env"] = kwargs
        return EnvPair(FakeEnv("original"), FakeEnv("shift"))

    def make_agent(env_pair, train_kwargs=None, eval_kwargs=None, **kwargs):
        return ScriptedAgent({"original": lambda steps: 300., "shift": lambda steps: 100.})

    domain.make_env_pair, domain.make_agent = make_env_pair, make_agent
    monkeypatch.setitem(sys.modules, "fake_ds_domain_set", domain)
    config = tmp_path / "config.ini"
    config.write_text(f"""
[run]
kpi = adaptation
domain = fake_ds_domain_set
save_path = {tmp_path / "unused"}

[env]
seed = 1

[kpi]
fine_tune_budget = 2000
train_steps = 1000
acceptance_threshold = 100.
""")
    out = tmp_path / "overridden"
    main(["--config", str(config), "--set", f"run.save_path={out}", "--set", "env.seed=7",
          "--set", 'env.common={"n_agents": 3}'])
    assert received["env"] == {"seed": 7, "common": {"n_agents": 3}}
    assert (out / "adaptation_results.json").exists() and not (tmp_path / "unused").exists()
    used = json.loads((out / "adaptation_config.json").read_text())
    assert used["env"] == {"seed": 7, "common": {"n_agents": 3}} and used["run"]["save_path"] == str(out)
    with pytest.raises(SystemExit):
        main(["--config", str(config), "--set", "no_section=1"])


def test_runner_generalization_gap_with_baselines(tmp_path, monkeypatch):
    """The [baselines] section goes to the domain's make_baselines, its agents to the KPI."""
    received = {}
    domain = types.ModuleType("fake_ds_domain_baselines")
    domain.make_env_pair = lambda **kwargs: EnvPair(FakeEnv("original"), FakeEnv("shift"))
    domain.make_agent = lambda env_pair, train_kwargs=None, eval_kwargs=None, **kwargs: ScriptedAgent(
        {"original": lambda steps: 300., "shift": lambda steps: 100.})

    def make_baselines(env_pair, names=(), eval_kwargs=None):
        received["baselines"] = (list(names), eval_kwargs)
        return {name: ScriptedAgent({"original": lambda steps: 200., "shift": lambda steps: 150.}) for name in names}

    domain.make_baselines = make_baselines
    monkeypatch.setitem(sys.modules, "fake_ds_domain_baselines", domain)
    config = tmp_path / "config.ini"
    config.write_text(f"""
[run]
kpi = generalization_gap
domain = fake_ds_domain_baselines
save_path = {tmp_path / "results"}

[eval]
n_eval_episodes = 2

[baselines]
names = ["heuristic"]
""")
    results = main(["--config", str(config)])
    assert received["baselines"] == (["heuristic"], {"n_eval_episodes": 2})
    assert results["agent"]["generalization_gap"] == 200.
    assert results["baselines"]["heuristic"]["generalization_gap"] == 50.
    assert results["agent_vs_baselines"]["heuristic"]["gap_difference"] == 150.
    saved = json.loads((tmp_path / "results" / "generalization_gap_results.json").read_text())
    assert saved == results


def test_runner_rejects_baselines_for_kpis_without(tmp_path, monkeypatch):
    domain = types.ModuleType("fake_ds_domain_nobaselines")
    domain.make_env_pair = lambda **kwargs: EnvPair(FakeEnv("original"), FakeEnv("shift"))
    domain.make_agent = lambda env_pair, train_kwargs=None, eval_kwargs=None, **kwargs: ScriptedAgent({})
    monkeypatch.setitem(sys.modules, "fake_ds_domain_nobaselines", domain)
    config = tmp_path / "config.ini"
    config.write_text("""
[run]
kpi = forgetting_rate
domain = fake_ds_domain_nobaselines

[baselines]
names = ["heuristic"]
""")
    with pytest.raises(ValueError, match="does not use baselines"):
        main(["--config", str(config)])
