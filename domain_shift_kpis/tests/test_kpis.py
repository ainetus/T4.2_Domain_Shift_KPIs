import json
import pathlib
import sys

import pytest

from domain_shift_kpis.core import FunctionalAgent
from domain_shift_kpis.kpis import DsAdaptation, DsForgettingRate, DsGeneralizationGap

from fakes import FakeEnv, ScriptedAgent

ORIGINAL, SHIFT = FakeEnv("original"), FakeEnv("shift")


def make_agent(original=lambda steps: 300., shift=lambda steps: 100. if steps < 5000 else 250.):
    return ScriptedAgent({"original": original, "shift": shift})


# --- adaptation time --------------------------------------------------------

def test_adaptation_time_adapts():
    agent = make_agent()
    kpi = DsAdaptation(agent, ORIGINAL, SHIFT, model_path="ckpt.zip")
    results = kpi.compute(acceptance_threshold=100., fine_tune_budget=10000, train_steps=1000)
    assert results == {"status": True, "performance_drop": 50., "initial_performance_drop": 200.,
                       "adaptation_time": 5000, "forgetting": 0.}
    assert agent.train_calls == [("shift", 1000)] * 5
    assert kpi.history["steps"] == [0, 1000, 2000, 3000, 4000, 5000]
    assert len(kpi.history["evaluations"]["original"]) == 1
    assert kpi.history["performance_drop"] == [200.] * 5 + [50.]


def test_adaptation_time_no_drop_no_training():
    agent = make_agent(shift=lambda steps: 290.)
    results = DsAdaptation(agent, ORIGINAL, SHIFT).compute(acceptance_threshold=100., fine_tune_budget=10000)
    assert results == {"status": True, "performance_drop": 10., "initial_performance_drop": 10.,
                       "adaptation_time": 0, "forgetting": 0.}
    assert agent.train_calls == []


def test_adaptation_time_budget_exhausted():
    agent = make_agent(shift=lambda steps: 100.)
    results = DsAdaptation(agent, ORIGINAL, SHIFT).compute(acceptance_threshold=100., fine_tune_budget=3000,
                                                               train_steps=1000)
    assert results == {"status": False, "performance_drop": 200., "initial_performance_drop": 200.,
                       "adaptation_time": 3000, "forgetting": 0.}


def _noisy_shift(steps):
    # one favourable evaluation at 2000 steps, then adapted for good from 5000 steps
    return 250. if steps == 2000 or steps >= 5000 else 100.


def test_adaptation_time_stops_at_first_evaluation_by_default():
    results = DsAdaptation(make_agent(shift=_noisy_shift), ORIGINAL, SHIFT).compute(
        acceptance_threshold=100., fine_tune_budget=10000, train_steps=1000)
    assert results == {"status": True, "performance_drop": 50., "initial_performance_drop": 200.,
                       "adaptation_time": 2000, "forgetting": 0.}


def test_adaptation_time_consecutive_evaluations():
    agent = make_agent(shift=_noisy_shift)
    kpi = DsAdaptation(agent, ORIGINAL, SHIFT)
    results = kpi.compute(acceptance_threshold=100., fine_tune_budget=10000, train_steps=1000, consecutive=3)
    # the isolated evaluation at 2000 steps does not count; adapted from 5000, confirmed at 7000
    assert results == {"status": True, "performance_drop": 50., "initial_performance_drop": 200.,
                       "adaptation_time": 5000, "forgetting": 0.}
    assert kpi.history["confirmed_at"] == 7000
    assert kpi.history["params"]["consecutive"] == 3
    assert agent.train_calls == [("shift", 1000)] * 7


def test_adaptation_time_consecutive_not_confirmed_within_budget():
    results = DsAdaptation(make_agent(shift=_noisy_shift), ORIGINAL, SHIFT).compute(
        acceptance_threshold=100., fine_tune_budget=6000, train_steps=1000, consecutive=3)
    assert results == {"status": False, "performance_drop": 50., "initial_performance_drop": 200.,
                       "adaptation_time": 6000, "forgetting": 0.}


def test_adaptation_time_consecutive_no_drop_needs_no_training():
    agent = make_agent(shift=lambda steps: 290.)
    results = DsAdaptation(agent, ORIGINAL, SHIFT).compute(acceptance_threshold=100., fine_tune_budget=10000,
                                                               consecutive=3)
    assert results == {"status": True, "performance_drop": 10., "initial_performance_drop": 10.,
                       "adaptation_time": 0, "forgetting": 0.}
    assert agent.train_calls == []


def test_adaptation_time_relative_threshold():
    # 20 % of the original performance (300): adapted once the drop is below 60
    kpi = DsAdaptation(make_agent(), ORIGINAL, SHIFT)
    results = kpi.compute(acceptance_threshold=0.2, threshold_mode="relative", fine_tune_budget=10000)
    assert results == {"status": True, "performance_drop": 50., "initial_performance_drop": 200.,
                       "adaptation_time": 5000, "forgetting": 0.}
    assert kpi.history["threshold"] == pytest.approx(60.)
    assert kpi.history["params"]["threshold_mode"] == "relative"


def test_adaptation_time_relative_threshold_not_reached():
    # 10 % of 300 is 30: the drop of 50 after adaptation is still too large
    results = DsAdaptation(make_agent(), ORIGINAL, SHIFT).compute(
        acceptance_threshold=0.1, threshold_mode="relative", fine_tune_budget=8000)
    assert results["status"] is False and results["adaptation_time"] == 8000


def test_adaptation_time_forgetting_after_fine_tuning():
    # the original performance decreases while fine-tuning on the shifted domain
    kpi = DsAdaptation(make_agent(original=lambda steps: 300. - steps / 100.), ORIGINAL, SHIFT)
    results = kpi.compute(acceptance_threshold=100., fine_tune_budget=10000)
    assert results["adaptation_time"] == 5000 and results["forgetting"] == 50.
    assert kpi.history["original_after"]["mean_reward"] == 250.


def test_adaptation_time_improvement_is_not_forgetting():
    results = DsAdaptation(make_agent(original=lambda steps: 300. + steps), ORIGINAL, SHIFT).compute(
        acceptance_threshold=100., fine_tune_budget=10000)
    assert results["forgetting"] == 0.


def test_adaptation_time_no_fine_tuning_no_forgetting_evaluation():
    kpi = DsAdaptation(make_agent(shift=lambda steps: 290.), ORIGINAL, SHIFT)
    results = kpi.compute(acceptance_threshold=100., fine_tune_budget=10000)
    assert results["forgetting"] == 0. and "original_after" not in kpi.history


def test_adaptation_time_absolute_threshold_recorded():
    kpi = DsAdaptation(make_agent(), ORIGINAL, SHIFT)
    kpi.compute(acceptance_threshold=100., fine_tune_budget=10000)
    assert kpi.history["threshold"] == 100.
    assert kpi.history["params"]["threshold_mode"] == "absolute"


def test_relative_threshold_zero_reference_used_as_absolute():
    agent = make_agent(original=lambda steps: 0., shift=lambda steps: -0.1)
    kpi = DsAdaptation(agent, ORIGINAL, SHIFT)
    results = kpi.compute(acceptance_threshold=0.2, threshold_mode="relative", fine_tune_budget=10000)
    assert kpi.history["threshold"] == 0.2
    assert results["status"] is True and agent.train_calls == []


@pytest.mark.parametrize("kpi_class", [DsAdaptation, DsForgettingRate])
def test_unknown_threshold_mode_fails_before_evaluating(kpi_class):
    agent = make_agent()
    with pytest.raises(ValueError, match="threshold_mode"):
        kpi_class(agent, ORIGINAL, SHIFT).compute(acceptance_threshold=0.2, threshold_mode="percent",
                                                  fine_tune_budget=1000)
    assert agent.train_calls == []


def test_negative_relative_threshold_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        DsAdaptation(make_agent(), ORIGINAL, SHIFT).compute(acceptance_threshold=-0.2, threshold_mode="relative",
                                                                fine_tune_budget=1000)


@pytest.mark.parametrize("consecutive", [0, -1, 1.5])
def test_adaptation_time_rejects_invalid_consecutive(consecutive):
    with pytest.raises(ValueError):
        DsAdaptation(make_agent(), ORIGINAL, SHIFT).compute(acceptance_threshold=100., fine_tune_budget=1000,
                                                                consecutive=consecutive)


def test_adaptation_time_matches_v1():
    """Same functions and environments through the former package (kept as
    ``old/domain_shift_kpis_bkp``) and this one give the same results; skipped once
    ``old/`` is removed."""
    old = pathlib.Path(__file__).resolve().parents[2] / "old"
    if old.is_dir() and str(old) not in sys.path:
        sys.path.append(str(old))
    DsAdaptationTimeV1 = pytest.importorskip("domain_shift_kpis_bkp.adaptation_time").DsAdaptationTime
    BaseAgent = pytest.importorskip("domain_shift_kpis_bkp.agents").BaseAgent

    class Model(BaseAgent):
        def __init__(self):
            super().__init__("model")
            self.n_train = 0

        def load(self, path):
            self.n_train = 0

    def train(model, env, **kwargs):
        model.n_train += 1
        return model

    def evaluate(model, env, **kwargs):
        if env is ORIGINAL:
            return 300., 50.
        return (100., 40.) if model.n_train < 5 else (250., 50.)

    params = dict(acceptance_threshold=100., fine_tune_budget=int(1e4))
    v1 = DsAdaptationTimeV1(Model(), ORIGINAL, SHIFT, trained_model_path="ckpt.zip").compute(
        agent_train_fun=train, agent_train_kwargs={}, agent_eval_fun=evaluate, agent_eval_kwargs={},
        min_train_steps=1000, **params)
    agent = FunctionalAgent(Model(), train, evaluate)
    v2 = DsAdaptation(agent, ORIGINAL, SHIFT, model_path="ckpt.zip").compute(train_steps=1000, **params)
    # v2 also reports initial_performance_drop
    assert {key: v2[key] for key in v1} == v1


# --- forgetting rate --------------------------------------------------------

def test_forgetting_rate_until_adapted():
    agent = make_agent(original=lambda steps: 300. - steps / 100.)
    kpi = DsForgettingRate(agent, ORIGINAL, SHIFT, model_path="ckpt.zip")
    results = kpi.compute(fine_tune_budget=10000, train_steps=1000, acceptance_threshold=100.)
    assert results == {"forgetting_rate": pytest.approx(50. / 300.),
                       "forgetting": 50.,
                       "max_forgetting": 50.,
                       "original_before": 300.,
                       "original_after": 250.,
                       "shift_before": 100.,
                       "shift_after": 250.,
                       "fine_tune_steps": 5000,
                       "adapted": True}
    assert kpi.history["forgetting"] == [0., 10., 20., 30., 40., 50.]
    assert len(kpi.history["evaluations"]["original"]) == len(kpi.history["steps"]) == 6


def test_forgetting_rate_relative_threshold():
    # 1/3 of the original performance (300) is the absolute threshold of 100 of the test above
    agent = make_agent(original=lambda steps: 300. - steps / 100.)
    kpi = DsForgettingRate(agent, ORIGINAL, SHIFT)
    results = kpi.compute(fine_tune_budget=10000, train_steps=1000, acceptance_threshold=1 / 3,
                          threshold_mode="relative")
    assert results["adapted"] is True and results["fine_tune_steps"] == 5000
    assert kpi.history["threshold"] == pytest.approx(100.)


def test_forgetting_rate_whole_budget_tracks_max():
    # the original performance first drops then partly recovers
    agent = make_agent(original=lambda steps: {0: 300., 1000: 200., 2000: 240.}[steps])
    results = DsForgettingRate(agent, ORIGINAL, SHIFT).compute(fine_tune_budget=2000, train_steps=1000)
    assert results["forgetting"] == 60.
    assert results["max_forgetting"] == 100.
    assert results["forgetting_rate"] == pytest.approx(0.2)
    assert results["adapted"] is None
    assert results["fine_tune_steps"] == 2000


def test_forgetting_rate_no_fine_tuning_needed():
    agent = make_agent(shift=lambda steps: 290.)
    results = DsForgettingRate(agent, ORIGINAL, SHIFT).compute(fine_tune_budget=10000, acceptance_threshold=100.)
    assert results["forgetting_rate"] == 0. and results["fine_tune_steps"] == 0 and results["adapted"] is True
    assert agent.train_calls == []


def test_forgetting_rate_improvement_is_not_forgetting():
    agent = make_agent(original=lambda steps: 300. + steps)
    results = DsForgettingRate(agent, ORIGINAL, SHIFT).compute(fine_tune_budget=1000, train_steps=1000)
    assert results["forgetting"] == 0. and results["original_after"] == 1300.


def test_forgetting_rate_zero_reference():
    agent = make_agent(original=lambda steps: 0. - steps / 100.)
    results = DsForgettingRate(agent, ORIGINAL, SHIFT).compute(fine_tune_budget=1000, train_steps=1000)
    assert results["forgetting_rate"] is None and results["forgetting"] == 10.


# --- shared behaviour -------------------------------------------------------

def test_each_compute_restarts_from_checkpoint():
    agent = make_agent(original=lambda steps: 300. - steps / 100.)
    first = DsAdaptation(agent, ORIGINAL, SHIFT, model_path="ckpt.zip").compute(
        acceptance_threshold=100., fine_tune_budget=10000)
    second = DsForgettingRate(agent, ORIGINAL, SHIFT, model_path="ckpt.zip").compute(
        fine_tune_budget=10000, acceptance_threshold=100.)
    assert agent.loaded_from == ["ckpt.zip", "ckpt.zip"]
    assert second["original_before"] == 300.
    assert second["fine_tune_steps"] == first["adaptation_time"] == 5000


def test_results_saved_per_kpi(tmp_path):
    agent = make_agent()
    DsAdaptation(agent, ORIGINAL, SHIFT).compute(acceptance_threshold=100., fine_tune_budget=10000,
                                                     save_path=str(tmp_path))
    DsForgettingRate(agent, ORIGINAL, SHIFT).compute(fine_tune_budget=1000, save_path=str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "adaptation_history.json", "adaptation_results.json",
        "forgetting_rate_history.json", "forgetting_rate_results.json"]
    history = json.loads((tmp_path / "forgetting_rate_history.json").read_text())
    assert history["kpi"] == "forgetting_rate" and history["params"]["fine_tune_budget"] == 1000


def test_plot_history(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from domain_shift_kpis.utils import plot_history

    kpi = DsAdaptation(make_agent(), ORIGINAL, SHIFT)
    kpi.compute(acceptance_threshold=100., fine_tune_budget=10000)
    plot_history(kpi.history, save_path=str(tmp_path / "history.png"), show=False)
    assert (tmp_path / "history.png").exists()


def test_metric_selection():
    from domain_shift_kpis.core import EvalResult

    class SuccessAgent(ScriptedAgent):
        def evaluate(self, env):
            rate = 0.9 if env.name == "original" else min(0.9, 0.3 + self.trained_steps / 10000)
            return EvalResult(mean_reward=0., metrics={"success_rate": rate})

    results = DsAdaptation(SuccessAgent({}), ORIGINAL, SHIFT).compute(
        acceptance_threshold=0.15, fine_tune_budget=10000, metric="success_rate")
    assert results["status"] and results["adaptation_time"] == 5000


# --- generalization gap -----------------------------------------------------

def test_generalization_gap_with_baselines():
    agent = make_agent(shift=lambda steps: 100.)
    baselines = {"heuristic": ScriptedAgent({"original": lambda s: 200., "shift": lambda s: 180.}),
                 "random": ScriptedAgent({"original": lambda s: 50., "shift": lambda s: 70.})}
    kpi = DsGeneralizationGap(agent, ORIGINAL, SHIFT, model_path="ckpt.zip", baselines=baselines)
    results = kpi.compute()
    assert results == {
        "metric": "mean_reward", "train_steps": 0,
        "agent": {"reference_reward": 300., "shift_reward": 100., "reward_drop": 200.,
                  "generalization_gap": 200., "relative_gap": 200. / 300., "gap_std_error": None},
        "baselines": {
            "heuristic": {"reference_reward": 200., "shift_reward": 180., "reward_drop": 20.,
                          "generalization_gap": 20., "relative_gap": 0.1, "gap_std_error": None},
            "random": {"reference_reward": 50., "shift_reward": 70., "reward_drop": -20.,
                       "generalization_gap": 20., "relative_gap": 0.4, "gap_std_error": None}},
        "agent_vs_baselines": {
            "heuristic": {"gap_difference": 180., "relative_gap_difference": pytest.approx(200. / 300. - 0.1)},
            "random": {"gap_difference": 180., "relative_gap_difference": pytest.approx(200. / 300. - 0.4)}}}
    assert agent.loaded_from == ["ckpt.zip"] and agent.train_calls == []
    assert set(kpi.history["evaluations"]) == {"reference", "shift", "heuristic/reference", "heuristic/shift",
                                               "random/reference", "random/shift"}
    assert kpi.history["steps"] == [0]


def test_generalization_gap_is_absolute():
    results = DsGeneralizationGap(make_agent(shift=lambda steps: 350.), ORIGINAL, SHIFT).compute()
    assert results["agent"]["generalization_gap"] == 50. and results["agent"]["reward_drop"] == -50.
    assert results["baselines"] == {} and results["agent_vs_baselines"] == {}


def test_generalization_gap_trains_on_the_reference_domain_first():
    agent = make_agent(original=lambda steps: 300. if steps >= 1000 else 0.)
    results = DsGeneralizationGap(agent, ORIGINAL, SHIFT).compute(train_steps=1000)
    assert agent.train_calls == [("original", 1000)]
    assert results["agent"]["reference_reward"] == 300. and results["train_steps"] == 1000


def test_generalization_gap_std_error_and_zero_reference():
    from domain_shift_kpis.core import EvalResult

    class EpisodeAgent(ScriptedAgent):
        def evaluate(self, env):
            rewards = [0., 0., 0., 0.] if env.name == "original" else [1., 2., 3., 4.]
            return EvalResult.from_episodes(rewards)

    results = DsGeneralizationGap(EpisodeAgent({}), ORIGINAL, SHIFT).compute()
    assert results["agent"]["generalization_gap"] == 2.5 and results["agent"]["relative_gap"] is None
    # variance 5/3 on 4 shifted episodes, 0 on the reference ones
    assert results["agent"]["gap_std_error"] == pytest.approx((5. / 3. / 4.) ** 0.5)
    assert DsGeneralizationGap(EpisodeAgent({}), ORIGINAL, SHIFT).compute(
        metric="std_reward")["agent"]["gap_std_error"] is None
