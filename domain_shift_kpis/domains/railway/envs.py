"""Railway (Flatland) scenario distributions and original/shifted pairs.

A KPI environment is a :class:`RailwayScenarios`: a new scenario per training
episode (``sample_train()``), fixed held-out ones for evaluation (``eval_seeds``).

Sources (``source`` of :func:`make_env_pair`):

``"ecml2026"``
    ECML 2026 topology (150 x 120, 5 scenes), lines re-sampled at each seed.
    Parameters: ``scene``, ``line_length`` (2: no intermediate stop), ``n_agents``
    (int or ``[lo, hi]``), ``speed_ratios``, ``malfunction_interval``,
    ``malfunction_duration`` (``None``: competition values).
``"generator"``
    Random sparse maps, any parameter of ``flatland.env_generation.env_generator``.
``"files"``
    Persisted environments: ``train_files``, ``eval_files`` (globs relative to
    ``root``); the seed only changes the malfunctions.
"""
from __future__ import annotations

import copy
import functools
import glob
import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from gymnasium import spaces

from ...core.env import EnvPair
from .observation import FastTreeObsBuilder

logger = logging.getLogger(__name__)

ASSETS = Path(__file__).resolve().parent / "assets" / "ecml2026"
ECML2026_SCENARIO = ASSETS / "level_0_scenario_1.pkl"
SOURCES = ("ecml2026", "generator", "files")
OBS_DIM = FastTreeObsBuilder.OBSERVATION_DIM + FastTreeObsBuilder.ACTION_MASK_SIZE
N_ACTIONS = 5
#: evaluation seeds start here, far from the training seeds, which start at 0
EVAL_SEED_START = 100_000


class RailwayScenarios:
    """A distribution of Flatland scenarios, with disjoint training and evaluation seeds.

    Parameters
    ----------
    name : str
        Label used in logs and results.
    build : Callable[[int, str], tuple]
        ``build(seed, split) -> (RailEnv, observations)``, ``split`` being ``"train"``
        or ``"eval"``; the environment must be reset with ``seed``.
    spec : dict
        Parameters of the distribution, reported in the results.
    n_eval_episodes : int
        Number of evaluation scenarios.
    train_seed_start, eval_seed_start : int
        First training and evaluation seeds.
    """

    observation_space = spaces.Box(low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
    action_space = spaces.Discrete(N_ACTIONS)

    def __init__(self,
                 name: str,
                 build: Callable[[int, str], Tuple[Any, Dict]],
                 spec: Optional[dict] = None,
                 n_eval_episodes: int = 10,
                 train_seed_start: int = 0,
                 eval_seed_start: int = EVAL_SEED_START):
        self.name = name
        self.spec = dict(spec or {})
        self._build = build
        self.eval_seeds = list(range(eval_seed_start, eval_seed_start + int(n_eval_episodes)))
        self._next_train_seed = int(train_seed_start)
        self._train_seed_start = int(train_seed_start)

    def sample_train(self) -> Tuple[Any, Dict]:
        """A new training scenario, reset and ready to step."""
        seed = self._next_train_seed
        if seed in self.eval_seeds:
            raise RuntimeError(f"Training seed {seed} reached the evaluation seeds of '{self.name}'")
        self._next_train_seed += 1
        return self.make(seed, "train")

    def eval_episodes(self) -> Iterator[Tuple[int, Any, Dict]]:
        """``(seed, env, observations)`` of each evaluation scenario."""
        for seed in self.eval_seeds:
            env, obs = self.make(seed, "eval")
            yield seed, env, obs

    def make(self, seed: int, split: str = "eval") -> Tuple[Any, Dict]:
        _release_finished_envs()
        return self._build(seed, split)

    def reset_train_seeds(self) -> None:
        self._next_train_seed = self._train_seed_start

    def __repr__(self) -> str:
        return f"RailwayScenarios({self.name!r}, {self.spec})"


# ----------------------------------------------------------------------
# Builders
# ----------------------------------------------------------------------

def _rewards():
    from flatland.envs.rewards import ECML2026Rewards
    return ECML2026Rewards()


def _set_malfunctions(env, interval: Optional[float], duration: Optional[Sequence[int]]) -> None:
    """Replace the rate and/or duration of the random malfunctions of ``env``.

    Malfunctions are drawn by the ``MalfunctionEffectsGenerator`` instances of
    ``env.effects_generator``; the departure delays at stops
    (``IntermediateStopMalfunctionEffectsGenerator``) are left unchanged.
    """
    if interval is None and duration is None:
        return
    from flatland.envs.malfunction_effects_generators import MalfunctionEffectsGenerator
    from flatland.envs.malfunction_generators import MalfunctionParameters, NoMalfunctionGen, ParamMalfunctionGen

    generators = getattr(env.effects_generator, "effects_generators", (env.effects_generator,))
    targets = [g for g in generators if isinstance(g, MalfunctionEffectsGenerator)]
    if not targets:
        raise RuntimeError("No MalfunctionEffectsGenerator found in the environment")
    for target in targets:
        current = getattr(target.malfunction_generator, "MFP", None)
        rate = (current.malfunction_rate if current is not None else 0.0) if interval is None else \
            (0.0 if not interval or interval < 0 else 1.0 / float(interval))
        lo, hi = duration if duration is not None else \
            ((current.min_duration, current.max_duration) if current is not None else (20, 50))
        target.malfunction_generator = NoMalfunctionGen() if rate == 0 else \
            ParamMalfunctionGen(MalfunctionParameters(malfunction_rate=rate, min_duration=int(lo), max_duration=int(hi)))
    env.malfunction_generator = targets[0].malfunction_generator


def _release_finished_envs() -> None:
    """Free finished episodes: two ``lru_cache`` methods of ``RailEnv`` keep the last 128 envs (~50 MB each)."""
    from flatland.envs.rail_env import RailEnv
    for name in ("_is_speed_zero", "_fast_state_position_sync_check"):
        method = getattr(RailEnv, name, None)
        if hasattr(method, "cache_clear"):
            method.cache_clear()


def _reuse_rail(env) -> None:
    """Make every reset of ``env`` (and of its copies) reuse the rail of the first one.

    Flatland caches the methods of ``GridTransitionMap`` in process-wide ``lru_cache``s
    (up to 4M entries each) keyed by the uuid of the rail, and each regenerated rail
    gets a new uuid: regenerating the same rail at each reset leaks 30-50 MB per
    episode. The topology of the ``ecml2026`` and ``files`` sources never changes, so
    the rail (and the station hints the line generator needs) is generated once.
    """
    generate = env.rail_generator
    memo = {}

    def rail_generator(*args, **kwargs):
        if "product" not in memo:
            memo["product"] = generate(*args, **kwargs)
        return memo["product"]

    env.rail_generator = rail_generator


def _memoize_line_shortest_paths() -> None:
    """Memoize the shortest paths the Flatland line generator computes at each reset.

    With intermediate stops (``line_length`` > 2), ``sparse_line_generator`` calls
    ``get_k_shortest_paths`` between consecutive stations of every train: ~3.7 s per
    train on the ECML 2026 map, i.e. more than a minute per reset against a few
    seconds for the episode itself. The result only depends on the rail and the end
    points, so it is cached under a digest of the rail grid (valid for any source).
    """
    from flatland.envs import line_generators

    if getattr(line_generators.get_k_shortest_paths, "_memoized", False):
        return
    compute = line_generators.get_k_shortest_paths

    @functools.lru_cache(maxsize=100_000)
    def cached(grid_digest, source_position, source_direction, target_position, rail_holder):
        return tuple(compute(None, source_position, source_direction, target_position, rail=rail_holder.rail))

    class _RailHolder:  # carries the rail into the cached call without being part of the key
        __slots__ = ("rail",)

        def __init__(self, rail):
            self.rail = rail

        def __hash__(self):
            return 0

        def __eq__(self, other):
            return isinstance(other, _RailHolder)

    def get_k_shortest_paths(env, source_position, source_direction, target_position=None, k=1, *args, rail=None,
                             **kwargs):
        if env is not None or rail is None or k != 1 or args or kwargs:
            return compute(env, source_position, source_direction, target_position, k, *args, rail=rail, **kwargs)
        digest = hashlib.blake2b(np.ascontiguousarray(rail.grid).tobytes(), digest_size=16).digest()
        return list(cached(digest, tuple(source_position), int(source_direction), tuple(target_position),
                           _RailHolder(rail)))

    get_k_shortest_paths._memoized = True
    line_generators.get_k_shortest_paths = get_k_shortest_paths


def _clear_transition_caches() -> None:
    """Empty the ``lru_cache``s of the Flatland transition maps (see :func:`_reuse_rail`).

    Needed when every scenario has a new rail (``generator`` source); only costs the
    cache warm-up of the environments still alive.
    """
    from flatland.core.transition_map import GridTransitionMap
    from flatland.envs.rail_grid_transition_map import RailGridTransitionMap
    for cls in (GridTransitionMap, RailGridTransitionMap):
        for attr in vars(cls).values():
            if hasattr(attr, "cache_clear"):
                attr.cache_clear()


def ecml2026_builder(scene: Optional[str] = "scene_1",
                     line_length: int = 2,
                     n_agents: Union[int, Sequence[int]] = 10,
                     speed_ratios: Optional[Dict[float, float]] = None,
                     malfunction_interval: Optional[float] = None,
                     malfunction_duration: Optional[Sequence[int]] = None,
                     scenario_path: Optional[str] = None) -> Callable[[int, str], Tuple[Any, Dict]]:
    """Scenarios sampled on the ECML 2026 topology (see the module docstring)."""
    from flatland.envs.line_generators import sparse_line_generator
    from flatland.envs.persistence import RailEnvPersister

    from .sampling import sampling_env_generator

    template, _ = RailEnvPersister.load_new(str(scenario_path or ECML2026_SCENARIO),
                                            obs_builder=FastTreeObsBuilder(), rewards=_rewards())
    template = sampling_env_generator(template, line_length=line_length, scene=scene)
    if speed_ratios is not None:
        template.line_generator = sparse_line_generator(
            speed_ratio_map={float(k): float(v) for k, v in dict(speed_ratios).items()}, line_length=line_length)
    _set_malfunctions(template, malfunction_interval, malfunction_duration)
    _reuse_rail(template)
    _memoize_line_shortest_paths()
    agents_range = (int(n_agents), int(n_agents)) if np.isscalar(n_agents) else tuple(int(n) for n in n_agents)

    def build(seed: int, split: str):
        # a fresh copy per episode: a reused RailEnv would not replay the same malfunctions
        env = copy.deepcopy(template)
        lo, hi = agents_range
        env.number_of_agents = int(np.random.default_rng(seed).integers(lo, hi + 1))
        obs, _ = env.reset(random_seed=int(seed))
        return env, obs

    return build


def generator_builder(**env_generator_kwargs) -> Callable[[int, str], Tuple[Any, Dict]]:
    """Random sparse maps of Flatland's ``env_generator`` (see the module docstring)."""
    from flatland.env_generation.env_generator import env_generator

    kwargs = dict(env_generator_kwargs)
    if "speed_ratios" in kwargs and kwargs["speed_ratios"] is not None:
        kwargs["speed_ratios"] = {float(k): float(v) for k, v in dict(kwargs["speed_ratios"]).items()}

    def build(seed: int, split: str):
        _clear_transition_caches()  # a new rail per scenario, see _reuse_rail
        env, obs, _ = env_generator(seed=int(seed), obs_builder_object=FastTreeObsBuilder(),
                                    rewards=_rewards(), **kwargs)
        return env, obs

    return build


def _expand(patterns: Union[str, Sequence[str]], root: Optional[str]) -> List[str]:
    patterns = [patterns] if isinstance(patterns, str) else list(patterns)
    paths = []
    for pattern in patterns:
        full = os.path.join(root, pattern) if root and not os.path.isabs(pattern) else pattern
        matches = sorted(glob.glob(full))
        if not matches:
            raise FileNotFoundError(f"No scenario file matches {full}")
        paths.extend(matches)
    return paths


def files_builder(train_files: Union[str, Sequence[str]],
                  eval_files: Union[str, Sequence[str]],
                  root: Optional[str] = None,
                  malfunction_interval: Optional[float] = None,
                  malfunction_duration: Optional[Sequence[int]] = None) -> Callable[[int, str], Tuple[Any, Dict]]:
    """Persisted scenarios, e.g. the Zenodo set of KPI-PF-026 (see the module docstring).

    Training seed ``k`` replays ``train_files[k % len(train_files)]``; evaluation
    seed ``EVAL_SEED_START + i`` replays ``eval_files[i % len(eval_files)]``.
    """
    from flatland.envs.persistence import RailEnvPersister

    split_files = {"train": _expand(train_files, root), "eval": _expand(eval_files, root)}
    overlap = set(split_files["train"]) & set(split_files["eval"])
    if overlap:
        logger.warning("%d scenario files are used both for training and evaluation", len(overlap))

    templates = {}

    def build(seed: int, split: str):
        files = split_files[split]
        index = seed - EVAL_SEED_START if split == "eval" else seed
        path = files[index % len(files)]
        if path not in templates:
            template, _ = RailEnvPersister.load_new(path, obs_builder=FastTreeObsBuilder(), rewards=_rewards())
            _set_malfunctions(template, malfunction_interval, malfunction_duration)
            _reuse_rail(template)
            templates[path] = template
        env = copy.deepcopy(templates[path])  # fresh malfunction caches, see ecml2026_builder
        obs, _ = env.reset(random_seed=int(seed))
        return env, obs

    return build


BUILDERS = {"ecml2026": ecml2026_builder, "generator": generator_builder, "files": files_builder}


def make_scenarios(name: str, source: str, spec: dict, n_eval_episodes: int = 10,
                   train_seed_start: int = 0, eval_seed_start: int = EVAL_SEED_START) -> RailwayScenarios:
    if source not in BUILDERS:
        raise ValueError(f"Unknown scenario source '{source}'; available sources: {SOURCES}")
    return RailwayScenarios(name, BUILDERS[source](**spec), spec={"source": source, **spec},
                            n_eval_episodes=n_eval_episodes, train_seed_start=train_seed_start,
                            eval_seed_start=eval_seed_start)


def make_env_pair(source: str = "ecml2026",
                  reference: Optional[dict] = None,
                  shift: Optional[dict] = None,
                  common: Optional[dict] = None,
                  n_eval_episodes: int = 10,
                  train_seed_start: int = 0,
                  eval_seed_start: int = EVAL_SEED_START,
                  shift_source: Optional[str] = None) -> EnvPair:
    """Build the reference and shifted scenario distributions.

    Parameters
    ----------
    source : str
        ``"ecml2026"``, ``"generator"`` or ``"files"`` (see the module docstring).
    reference, shift : dict
        Parameters of each distribution, on top of ``common`` (default: scene_1 and scene_2).
    common : dict, optional
        Parameters shared by both distributions.
    n_eval_episodes : int
        Held-out scenarios of each evaluation.
    shift_source : str, optional
        Source of the shifted distribution, if not ``source``.
    """
    common = dict(common or {})
    shift_source = shift_source or source
    if source == "ecml2026" and reference is None and shift is None:
        reference, shift = {"scene": "scene_1"}, {"scene": "scene_2"}
    ref_spec = {**common, **copy.deepcopy(reference or {})}
    shift_spec = {**common, **copy.deepcopy(shift or {})}
    if ref_spec == shift_spec and shift_source == source:
        logger.warning("The reference and shifted distributions have the same parameters: no domain shift")
    env = make_scenarios("reference", source, ref_spec, n_eval_episodes, train_seed_start, eval_seed_start)
    env_shift = make_scenarios("shift", shift_source, shift_spec, n_eval_episodes, train_seed_start,
                               eval_seed_start)
    return EnvPair(env=env, env_shift=env_shift, extras={"source": source, "shift_source": shift_source})
