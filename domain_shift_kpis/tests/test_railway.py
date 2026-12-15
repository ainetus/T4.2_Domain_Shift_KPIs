"""Railway (Flatland) domain. Skipped without flatland-rl and torch (see envs/railway.yml)."""
import numpy as np
import pytest

pytest.importorskip("flatland")
pytest.importorskip("torch")

import torch  # noqa: E402

from domain_shift_kpis.core.env import check_same_spaces  # noqa: E402
from domain_shift_kpis.domains import get_domain  # noqa: E402
from domain_shift_kpis.domains.railway import ActorCritic, make_scenarios  # noqa: E402
from domain_shift_kpis.domains.railway.envs import ASSETS, EVAL_SEED_START, OBS_DIM  # noqa: E402
from domain_shift_kpis.kpis import DsAdaptation, DsGeneralizationGap  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore")
SMALL = {"line_length": 2, "n_agents": 3}


@pytest.fixture(scope="module")
def domain():
    return get_domain("railway")


@pytest.fixture
def pair(domain):
    return domain.make_env_pair(common=SMALL, n_eval_episodes=1)


def test_pair_shares_spaces_and_differs(pair):
    check_same_spaces(pair.env, pair.env_shift)
    assert pair.env.spec["scene"] == "scene_1" and pair.env_shift.spec["scene"] == "scene_2"
    _, env, obs = next(pair.env.eval_episodes())
    assert env.get_num_agents() == 3
    assert all(np.asarray(o).shape == (OBS_DIM,) for o in obs.values())


def test_shift_from_another_source(domain):
    random_maps = {"n_agents": 3, "x_dim": 30, "y_dim": 30, "n_cities": 2, "max_rail_pairs_in_city": 2,
                   "speed_ratios": {"1.0": 0.5, "0.5": 0.5}}
    pair = domain.make_env_pair(reference=SMALL, shift_source="generator", shift=random_maps, n_eval_episodes=1)
    check_same_spaces(pair.env, pair.env_shift)
    assert pair.env.spec["source"] == "ecml2026" and pair.env_shift.spec["source"] == "generator"
    _, env, obs = next(pair.env_shift.eval_episodes())
    assert (env.width, env.height, env.get_num_agents()) == (30, 30, 3)
    assert all(np.asarray(o).shape == (OBS_DIM,) for o in obs.values())


def test_train_and_eval_seeds_are_disjoint(pair):
    assert pair.env.eval_seeds == [EVAL_SEED_START]
    env, _ = pair.env.sample_train()
    first = [(a.initial_position, a.target) for a in env.agents]
    env, _ = pair.env.sample_train()
    second = [(a.initial_position, a.target) for a in env.agents]
    assert pair.env._next_train_seed == 2
    assert first != second


def test_evaluation_is_reproducible(domain, pair):
    agent = domain.make_agent(pair, checkpoint="starterkit")
    first, second = agent.evaluate(pair.env), agent.evaluate(pair.env)
    assert first.to_dict() == second.to_dict()
    assert 0.0 <= first.mean_reward <= 1.0
    assert {"success_rate", "raw_reward", "mean_episode_length"} <= set(first.metrics)


def test_starterkit_checkpoint_respects_mask():
    policy = ActorCritic.from_checkpoint(str(ASSETS / "starterkit_checkpoint.pt"))
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[36] = obs[38] = 1.0  # only DO_NOTHING and MOVE_FORWARD valid
    for _ in range(5):
        obs[:36] = np.random.default_rng(_).random(36)
        assert policy.act(obs) in (0, 2)


def test_training_changes_weights_and_load_restores_them(domain, pair, tmp_path):
    agent = domain.make_agent(pair, checkpoint="starterkit", train_kwargs={"rollout_steps": 128})
    path = str(tmp_path / "ckpt.pt")
    agent.save(path)
    before = [p.detach().clone() for p in agent.policy.parameters()]
    agent.train(pair.env, 200)
    assert agent.trainer.total_steps == 200
    assert any(not torch.equal(b, p) for b, p in zip(before, agent.policy.parameters()))
    agent.load(path)
    assert all(torch.equal(b, p) for b, p in zip(before, agent.policy.parameters()))
    assert agent.trainer.total_steps == 0


def test_scratch_initialisation_follows_the_seed(domain, pair):
    def weights(seed):
        return [p.detach().clone() for p in domain.make_agent(pair, seed=seed).policy.parameters()]
    first, again, other = weights(1), weights(1), weights(2)
    assert all(torch.equal(a, b) for a, b in zip(first, again))
    assert not all(torch.equal(a, b) for a, b in zip(first, other))


def test_rollout_continues_across_train_calls(domain, pair):
    agent = domain.make_agent(pair, train_kwargs={"rollout_steps": 64})
    agent.train(pair.env, 50)
    env = agent.trainer._env
    agent.train(pair.env, 50)
    assert agent.trainer._env is env and env._elapsed_steps == 100


def test_malfunction_override():
    from flatland.envs.malfunction_effects_generators import MalfunctionEffectsGenerator
    scenarios = make_scenarios("malf", "ecml2026", {**SMALL, "malfunction_interval": 100}, n_eval_episodes=1)
    env, _ = scenarios.make(0)
    generators = [g for g in env.effects_generator.effects_generators if isinstance(g, MalfunctionEffectsGenerator)]
    assert generators and all(g.malfunction_generator.MFP.malfunction_rate == pytest.approx(0.01) for g in generators)


def test_adaptation_time_runs_on_railway(domain, pair, tmp_path):
    agent = domain.make_agent(pair, checkpoint="starterkit", train_kwargs={"rollout_steps": 128})
    path = str(tmp_path / "ckpt.pt")
    agent.save(path)
    kpi = DsAdaptation(agent, pair.env, pair.env_shift, model_path=path)
    results = kpi.compute(acceptance_threshold=-1.0, fine_tune_budget=200, train_steps=100)
    assert results["status"] is False and results["adaptation_time"] == 200
    assert kpi.history["steps"] == [0, 100, 200]


def test_finished_episodes_are_freed():
    """Flatland's lru_caches on RailEnv methods must not keep finished episodes alive."""
    import gc
    from flatland.envs.rail_env import RailEnv
    scenarios = make_scenarios("mem", "ecml2026", SMALL, n_eval_episodes=1)
    for _ in range(5):
        env, _ = scenarios.sample_train()
        env.step({h: 2 for h in env.get_agent_handles()})
        del env
    scenarios.make(0)  # building a scenario releases the previous ones
    gc.collect()
    # the template and the last scenario at most (plus envs of other tests still referenced)
    assert sum(isinstance(o, RailEnv) for o in gc.get_objects()) <= 4


def test_generalization_gap_runs_on_railway_with_baselines(domain, pair):
    agent = domain.make_agent(pair, checkpoint="starterkit")
    baselines = domain.make_baselines(pair)
    assert sorted(baselines) == ["do_nothing", "shortest_path"]
    with pytest.raises(NotImplementedError):
        baselines["do_nothing"].train(pair.env, 10)
    results = DsGeneralizationGap(agent, pair.env, pair.env_shift, baselines=baselines).compute()
    agent = results["agent"]
    assert agent["generalization_gap"] == pytest.approx(abs(agent["reference_reward"] - agent["shift_reward"]))
    assert (results["baselines"]["do_nothing"]["reference_reward"]
            < results["baselines"]["shortest_path"]["reference_reward"])
    assert set(results["agent_vs_baselines"]) == {"do_nothing", "shortest_path"}
    with pytest.raises(ValueError):
        domain.make_baselines(pair, names=["random"])
