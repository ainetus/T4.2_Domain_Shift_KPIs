import ast
import configparser
from typing import Any, Dict


def load_config(path: str) -> Dict[str, Dict[str, Any]]:
    """Read an INI configuration into ``{section: {key: value}}``.

    Each value is parsed as a Python literal (numbers, strings, lists, dicts,
    ``True``/``None``...) with ``ast.literal_eval``, which, unlike ``eval``,
    cannot execute code. A value which is not a literal is kept as a plain
    string, so ``kpi = forgetting_rate`` and ``kpi = "forgetting_rate"`` are
    equivalent. The ``DEFAULT`` section is not used.
    """
    parser = configparser.ConfigParser()
    if not parser.read(path):
        raise FileNotFoundError(f"No configuration file at {path}")
    return {section: {key: _parse(value) for key, value in parser.items(section, raw=True)
                      if key not in parser.defaults()}
            for section in parser.sections()}


def _parse(value: str) -> Any:
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value.strip()
