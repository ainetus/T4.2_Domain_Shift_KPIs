import json
from typing import Any

import numpy as np


class NpEncoder(json.JSONEncoder):
    """JSON encoder for numpy types.

    Taken from https://java2blog.com/object-of-type-int64-is-not-json-serializable/
    """
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        # functions and classes (e.g. a reward class in the params) are saved by name
        if callable(o):
            return getattr(o, "__name__", str(o))
        return super().default(o)


def save_json(obj: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fs:
        json.dump(obj=obj, fp=fs, indent=4, sort_keys=True, cls=NpEncoder)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fs:
        return json.load(fs)
