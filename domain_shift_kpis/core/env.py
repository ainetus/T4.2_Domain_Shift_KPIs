"""Original/shifted environment pairs."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class EnvPair:
    """Original and shifted environments; ``extras``: domain objects (e.g. the raw Grid2Op envs)."""
    env: Any
    env_shift: Any
    extras: Dict[str, Any] = field(default_factory=dict)


def check_same_spaces(env: Any, env_shift: Any) -> None:
    """Check that the shift is distributional, not a change of interface.

    Same space types, same shape and dtype for boxes (bounds may differ, e.g.
    ``prod_p`` follows ``Pmax`` in Grid2Op), equal otherwise.

    Raises
    ------
    TypeError
        If one of the environments has no observation or action space.
    ValueError
        If the observation or action spaces differ.
    """
    for attr in ("observation_space", "action_space"):
        space = getattr(env, attr, None)
        space_shift = getattr(env_shift, attr, None)
        if space is None or space_shift is None:
            raise TypeError(f"Both environments must define `{attr}` to be compared; "
                            "pass check_spaces=False to skip this check")
        if not _same_schema(space, space_shift):
            raise ValueError(f"env and env_shift must share the same {attr}: the domain shift KPIs "
                             f"assume a distributional shift, not a schema change ({space} != {space_shift})")


def _same_schema(space: Any, other: Any) -> bool:
    """Same structure, box bounds excepted (see :func:`check_same_spaces`)."""
    if type(space) is not type(other):
        return False
    if hasattr(space, "low") and hasattr(space, "high") and hasattr(space, "shape"):
        return space.shape == other.shape and space.dtype == other.dtype
    children = getattr(space, "spaces", None)
    if isinstance(children, dict):
        return (children.keys() == other.spaces.keys()
                and all(_same_schema(children[key], other.spaces[key]) for key in children))
    if isinstance(children, (list, tuple)):
        return (len(children) == len(other.spaces)
                and all(_same_schema(a, b) for a, b in zip(children, other.spaces)))
    return space == other
