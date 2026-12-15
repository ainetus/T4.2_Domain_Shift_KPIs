"""Fixed-scenario evaluation of the power grid domain, on fake Grid2Op/gym objects."""
import numpy as np
import pytest

pytest.importorskip("grid2op")
pytest.importorskip("stable_baselines3")

from domain_shift_kpis.domains.power_grid import agents  # noqa: E402


class FakeRealData:
    def __init__(self, names):
        self.names = names

    def available_chronics(self):
        return [f"/data/chronics/{name}" for name in self.names]


class FakeG2opEnv:
    def __init__(self, names):
        self.chronics_handler = type("Handler", (), {"real_data": FakeRealData(names)})()
        self.space_prng = np.random.RandomState(0)
        self.seeds = []

    def seed(self, seed):
        self.seeds.append(seed)
        self.space_prng = np.random.RandomState(seed)


class FakeGymEnv:
    """Episodes whose rewards depend only on the chronic and the reset seed."""

    def __init__(self, names):
        self.init_env = FakeG2opEnv(names)
        self.unwrapped = self
        self.resets = []

    def reset(self, seed=None, options=None):
        self.resets.append((seed, options))
        self.rng = np.random.RandomState((seed or 0) + hash(options["time serie id"]) % 1000)
        self.length = 3 + self.rng.randint(5)
        self.t = 0
        return np.zeros(2, dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        return np.zeros(2, dtype=np.float32), float(self.rng.rand() + action), self.t >= self.length, False, {}


class FakeModel:
    def predict(self, obs, deterministic=True):
        return np.array(1), None


NAMES = [f"2035-01-{day:02d}_{i}" for day in range(1, 11) for i in range(2)]


def test_pick_scenarios_depends_only_on_names_and_seed():
    env, other = FakeGymEnv(NAMES), FakeGymEnv(list(reversed(NAMES)))
    picked = agents.pick_scenarios(env, 5, seed=3)
    assert picked == agents.pick_scenarios(other, 5, seed=3)
    assert len(set(picked)) == 5 and set(picked) <= set(NAMES)
    assert picked != agents.pick_scenarios(env, 5, seed=4)
    with pytest.raises(ValueError):
        agents.pick_scenarios(env, len(NAMES) + 1)


def test_evaluate_on_scenarios_is_reproducible_and_restores_the_seed():
    env = FakeGymEnv(NAMES)
    scenarios = agents.pick_scenarios(env, 4)
    first = agents.evaluate_on_scenarios(FakeModel(), env, scenarios, seed=7)
    second = agents.evaluate_on_scenarios(FakeModel(), env, scenarios, seed=7)
    assert first.episode_rewards == second.episode_rewards
    assert first.episode_lengths == second.episode_lengths
    assert [options["time serie id"] for _, options in env.resets[:4]] == scenarios
    # the Grid2Op env is reseeded after each evaluation, with a seed drawn from its
    # own state, not with the seed of the last episode
    assert len(env.init_env.seeds) == 2
    assert env.init_env.seeds[0] not in {seed for seed, _ in env.resets}


def test_evaluate_dispatches_on_fixed_scenarios():
    env = FakeGymEnv(NAMES)
    agent = type("Agent", (), {"nn_model": FakeModel(), "vec_normalize": None})()
    result = agents.evaluate(agent, env, fixed_scenarios=True, n_eval_episodes=3, deterministic=True)
    assert len(result.episode_rewards) == 3
    assert result.metrics["mean_episode_length"] == np.mean(result.episode_lengths)
    result = agents.evaluate(agent, env, scenarios=NAMES[:2])
    assert [options["time serie id"] for _, options in env.resets[-2:]] == NAMES[:2]


def test_evaluate_on_scenarios_rejects_vec_envs():
    env = FakeGymEnv(NAMES)
    env.num_envs = 1
    with pytest.raises(TypeError):
        agents.evaluate_on_scenarios(FakeModel(), env, NAMES[:1])



class FakeActionSpace:
    """Discrete gym action space whose do-nothing action is at ``do_nothing``."""

    def __init__(self, n, do_nothing):
        self.n, self.do_nothing = n, do_nothing

    def from_gym(self, index):
        return "do nothing" if index == self.do_nothing else f"action {index}"


def test_do_nothing_baseline_plays_the_do_nothing_action_of_each_env():
    env, shifted = FakeGymEnv(NAMES), FakeGymEnv(NAMES)
    for gym_env, index in ((env, 2), (shifted, 0)):
        gym_env.action_space = FakeActionSpace(4, index)
        gym_env.init_env.action_space = lambda change: "do nothing" if change == {} else None
    baseline = agents.make_baselines(None, eval_kwargs={"scenarios": NAMES[:2]})["do_nothing"]
    played = {}
    original_step = FakeGymEnv.step

    def step(self, action):
        played.setdefault(id(self), set()).add(action)
        return original_step(self, action)

    FakeGymEnv.step = step
    try:
        baseline.evaluate(env)
        baseline.evaluate(shifted)
    finally:
        FakeGymEnv.step = original_step
    assert played == {id(env): {2}, id(shifted): {0}}
    with pytest.raises(NotImplementedError):
        baseline.train(env, 10)
    with pytest.raises(ValueError):
        agents.make_baselines(None, names=["random"])
    env.action_space = FakeActionSpace(3, None)
    with pytest.raises(ValueError):
        agents.do_nothing_index(env)


def _dataset_available(name):
    try:
        from grid2op.MakeEnv.PathUtils import DEFAULT_PATH_DATA
    except ImportError:
        return False
    import os
    return os.path.isdir(os.path.join(DEFAULT_PATH_DATA, name))


@pytest.mark.skipif(not _dataset_available("ai4realnet_small"), reason="ai4realnet_small dataset not installed")
def test_heuristics_env_counts_every_grid2op_step():
    from domain_shift_kpis.domains.power_grid import make_env

    _, env = make_env("ai4realnet_small", seed=0, obs_attr_to_keep=("rho",),
                      action_space_path="ai4realnet_small_whole_action_space_merged.npz",
                      heuristics={"safe_max_rho": 0.95})
    scenario = agents.chronics_names(env)[0]
    totals = []
    for _ in range(2):
        env.reset(seed=1, options={"time serie id": scenario})
        reward, grid_steps, done = 0.0, 0, False
        while not done:
            _, r, done, _, info = env.step(0)
            reward += r
            grid_steps += info["grid_steps"]
        unwrapped = env.unwrapped
        assert reward == pytest.approx(unwrapped.episode_reward)
        assert grid_steps <= unwrapped.episode_steps  # the steps of reset are not in any step's info
        totals.append((unwrapped.episode_reward, unwrapped.episode_steps))
    assert totals[0] == totals[1]
