import json

import numpy as np
import pytest

from domain_shift_kpis.core import EvalResult, FunctionalAgent, check_same_spaces, fine_tune_iter
from domain_shift_kpis.domains import get_domain
from domain_shift_kpis.kpis import KPIS, get_kpi
from domain_shift_kpis.utils import NpEncoder, load_config

from fakes import FakeEnv, ScriptedAgent


def test_eval_result_coerce_tuple():
    result = EvalResult.coerce((np.float64(250.), np.float64(50.)))
    assert (result.mean_reward, result.std_reward) == (250., 50.)


def test_eval_result_coerce_dict_and_number():
    result = EvalResult.coerce({"episode_rewards": [1., 3.], "success_rate": 0.5})
    assert result.mean_reward == 2. and result.std_reward == 1.
    assert result.get("success_rate") == 0.5
    assert EvalResult.coerce(7).mean_reward == 7.


def test_eval_result_unknown_metric():
    with pytest.raises(KeyError, match="success_rate"):
        EvalResult(mean_reward=1.).get("success_rate")
    with pytest.raises(TypeError):
        EvalResult.coerce("bad")


def test_eval_result_from_episodes_is_json_serializable():
    result = EvalResult.from_episodes(np.array([1., 2., 3.]), np.array([10, 20, 30]), mean_episode_length=20.)
    assert result.to_dict()["episode_lengths"] == [10, 20, 30]
    json.dumps(result.to_dict(), cls=NpEncoder)


def test_functional_agent_forwards_steps_and_kwargs():
    calls = []

    def train(model, env, **kwargs):
        calls.append(kwargs)
        return model + 1

    agent = FunctionalAgent(0, train, lambda model, env, **kw: (model, 0.), train_kwargs={"lr": 1e-5})
    agent.train("env", 512)
    assert calls == [{"lr": 1e-5, "train_steps": 512}]
    assert agent.train_kwargs == {"lr": 1e-5}
    assert agent.model == 1
    assert agent.evaluate("env").mean_reward == 1.


def test_check_same_spaces():
    check_same_spaces(FakeEnv("a"), FakeEnv("b"))
    with pytest.raises(ValueError, match="observation_space"):
        check_same_spaces(FakeEnv("a"), FakeEnv("b", n_obs=4))
    with pytest.raises(ValueError, match="action_space"):
        check_same_spaces(FakeEnv("a"), FakeEnv("b", n_actions=3))
    with pytest.raises(TypeError):
        check_same_spaces("original_env", "shifted_env")


def test_check_same_spaces_ignores_box_bounds():
    gym = pytest.importorskip("gymnasium")
    from types import SimpleNamespace

    def env(high, shape=(3,), n=2):
        return SimpleNamespace(observation_space=gym.spaces.Box(0., high, shape=shape),
                               action_space=gym.spaces.Discrete(n))
    # e.g. Grid2Op prod_p bounds following the Pmax of the shifted dataset
    check_same_spaces(env(1.), env(2.))
    with pytest.raises(ValueError, match="observation_space"):
        check_same_spaces(env(1.), env(1., shape=(4,)))
    with pytest.raises(ValueError, match="action_space"):
        check_same_spaces(env(1.), env(1., n=3))


def test_fine_tune_iter_stops_at_budget():
    agent = ScriptedAgent({"shift": lambda steps: steps})
    env = FakeEnv("shift")
    rounds = list(fine_tune_iter(agent, env, {"shift": env}, budget=2500, train_steps=1000))
    assert [steps for steps, _ in rounds] == [1000, 2000, 3000]
    assert rounds[-1][1]["shift"].mean_reward == 3000
    with pytest.raises(ValueError):
        next(fine_tune_iter(agent, env, {}, budget=10, train_steps=0))


def test_load_config(tmp_path):
    path = tmp_path / "config.ini"
    path.write_text("[run]\nkpi = forgetting_rate\nsave_path = \"results\"\n"
                    "[kpi]\nfine_tune_budget = 1000\nacceptance_threshold = 2.5\n"
                    "[env]\nobs = [\"rho\",\n    \"prod_p\"]\nflag = True\n")
    config = load_config(str(path))
    assert config["run"] == {"kpi": "forgetting_rate", "save_path": "results"}
    assert config["kpi"] == {"fine_tune_budget": 1000, "acceptance_threshold": 2.5}
    assert config["env"] == {"obs": ["rho", "prod_p"], "flag": True}


def test_registries():
    assert set(KPIS) == {"adaptation", "forgetting_rate", "generalization_gap"}
    # former name of the adaptation KPI, still accepted
    assert get_kpi("adaptation_time") is get_kpi("adaptation")
    with pytest.raises(KeyError):
        get_kpi("policy_robustness")
    with pytest.raises(NotImplementedError):
        get_domain("atm").make_agent(None)
