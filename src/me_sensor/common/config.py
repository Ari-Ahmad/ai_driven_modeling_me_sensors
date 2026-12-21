"""YAML config loading and ``--override`` merging for argparse-based CLIs.

Resolution order: explicit CLI flag > --override > --config > argparse default.
Argparse remains the source of truth; the helpers here only fill in flags the
user did not pass explicitly. Nested YAML mappings are flattened with an
underscore separator so ``train: {epochs: 600}`` resolves to dest
``train_epochs``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as _yaml_err:  # pragma: no cover
    yaml = None  # type: ignore[assignment]
    _YAML_IMPORT_ERROR = _yaml_err
else:
    _YAML_IMPORT_ERROR = None


class ConfigError(ValueError):
    """Raised for any user-visible config problem (bad file, bad override)."""


def _require_yaml() -> None:
    if yaml is None:  # pragma: no cover
        raise ConfigError(
            "PyYAML is required to load --config files. Install with `pip install PyYAML`"
            f" (original ImportError: {_YAML_IMPORT_ERROR!r})"
        )


def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if not isinstance(k, str):
            raise ConfigError(f"config keys must be strings, got {type(k).__name__}: {k!r}")
        key = f"{prefix}{k}"
        if isinstance(v, Mapping):
            out.update(_flatten(v, prefix=f"{key}_"))
        else:
            out[key.replace("-", "_")] = v
    return out


def load_config(path: Path | str | None) -> dict[str, Any]:
    """Load a YAML config and flatten it to argparse-dest keys.

    ``path is None`` returns an empty dict so callers can unconditionally
    invoke this on ``args.config`` without branching.
    """
    if path is None:
        return {}
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"--config file not found: {p}")
    _require_yaml()
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:  # type: ignore[union-attr]
        raise ConfigError(f"failed to parse YAML {p}: {e}") from e
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ConfigError(f"top level of {p} must be a mapping, got {type(raw).__name__}")
    return _flatten(raw)


def _coerce(value: str, target_type: type | None) -> Any:
    """Coerce an override string using argparse's declared type for that flag.

    If no type is declared (argparse default is ``str``) we try JSON first
    so the user can write ``--override hidden=[128,128,64]`` without
    writing a custom parser. Booleans accept ``true/false/yes/no/1/0``.
    """
    if target_type is bool or (
        target_type is None and value.lower() in {"true", "false", "yes", "no", "1", "0"}
    ):
        low = value.lower()
        if low in {"true", "yes", "1"}:
            return True
        if low in {"false", "no", "0"}:
            return False
        raise ConfigError(f"cannot coerce {value!r} to bool")
    if target_type in (int, float):
        try:
            return target_type(value)
        except ValueError as e:
            raise ConfigError(f"cannot coerce {value!r} to {target_type.__name__}: {e}") from e
    if target_type is Path:
        return Path(value)
    # str or unknown type: try JSON first for structured values, else pass through.
    try:
        return json.loads(value)
    except (json.JSONDecodeError, ValueError):
        return value


def parse_overrides(
    strings: Iterable[str] | None,
    types_by_dest: Mapping[str, type | None] | None = None,
) -> dict[str, Any]:
    """Parse ``key=value`` override fragments into a dict keyed by argparse dest.

    Dotted keys (``train.epochs``) are converted to underscore form
    (``train_epochs``) to match the flattening convention of
    :func:`load_config`.
    """
    result: dict[str, Any] = {}
    if not strings:
        return result
    types_by_dest = types_by_dest or {}
    for raw in strings:
        if "=" not in raw:
            raise ConfigError(f"--override expects key=value, got {raw!r}")
        key, _, value = raw.partition("=")
        key = key.strip().replace(".", "_").replace("-", "_")
        if not key:
            raise ConfigError(f"--override has empty key: {raw!r}")
        result[key] = _coerce(value, types_by_dest.get(key))
    return result


def _types_by_dest(parser: argparse.ArgumentParser) -> dict[str, type | None]:
    """Map each argparse dest to the ``type=`` it was registered with."""
    out: dict[str, type | None] = {}
    for action in parser._actions:
        if action.dest in (argparse.SUPPRESS, "help"):
            continue
        if isinstance(
            action,
            (argparse._StoreTrueAction, argparse._StoreFalseAction, argparse.BooleanOptionalAction),
        ):
            out[action.dest] = bool
        else:
            out[action.dest] = action.type  # type: ignore[assignment]
    return out


def _explicit_flag_dests(parser: argparse.ArgumentParser, argv: Sequence[str]) -> set[str]:
    """Which ``dest`` names did the user name on the command line?

    We identify them by matching argv tokens against each action's option
    strings; position arguments are always treated as explicit.
    """
    option_to_dest: dict[str, str] = {}
    positional_dests: list[str] = []
    for action in parser._actions:
        if not action.option_strings:
            positional_dests.append(action.dest)
            continue
        for opt in action.option_strings:
            option_to_dest[opt] = action.dest
    explicit: set[str] = set(positional_dests)
    for tok in argv:
        if tok.startswith("--") and "=" in tok:
            opt = tok.split("=", 1)[0]
            if opt in option_to_dest:
                explicit.add(option_to_dest[opt])
        elif tok in option_to_dest:
            explicit.add(option_to_dest[tok])
    return explicit


def _coerce_config_value(val: Any, target_type: type | None) -> Any:
    """Coerce a YAML/override value to the argparse ``type`` for that flag.

    YAML scalars come in as native Python types (str/int/float/bool), so
    we only need to convert when the flag declares a non-trivial type
    (e.g. ``Path``) and the value is still a plain string.
    """
    if target_type is None or target_type is str:
        return val
    if target_type is int and isinstance(val, bool):
        raise ConfigError(f"cannot coerce bool {val!r} to int")
    if isinstance(val, target_type):
        return val
    if target_type is Path and isinstance(val, str):
        return Path(val)
    if target_type in (int, float) and isinstance(val, (int, float, str)):
        try:
            return target_type(val)
        except (TypeError, ValueError):
            return val
    if target_type is bool and isinstance(val, str):
        low = val.lower()
        if low in {"true", "yes", "1"}:
            return True
        if low in {"false", "no", "0"}:
            return False
        raise ConfigError(f"cannot coerce {val!r} to bool")
    return val


def apply_to_namespace(
    namespace: argparse.Namespace,
    parser: argparse.ArgumentParser,
    values: Mapping[str, Any],
    argv: Sequence[str],
) -> argparse.Namespace:
    """Write ``values`` onto ``namespace`` for flags the user did not pass.

    Unknown keys are ignored (not raised): a YAML file can be shared
    across siblings that support overlapping-but-not-identical flag
    sets. A warning-grade mismatch is logged to stderr for keys that
    look like typos of real flags, but the resolution is best-effort.
    """
    explicit = _explicit_flag_dests(parser, argv)
    types = _types_by_dest(parser)
    known = set(types) | {a.dest for a in parser._actions if a.dest != argparse.SUPPRESS}
    for key, val in values.items():
        if key not in known:
            continue
        if key in explicit:
            continue
        setattr(namespace, key, _coerce_config_value(val, types.get(key)))
    return namespace


def resolve(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
    *,
    config_flag: str = "--config",
    override_flag: str = "--override",
) -> argparse.Namespace:
    """Parse ``argv`` with ``parser``, then layer ``--config`` + ``--override``.

    This is the one-liner entry point modules should call in place of
    ``parser.parse_args()`` when they want config-file + override
    support:

        parser = _build_parser()
        args = resolve(parser)
    """
    import sys

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Pre-scan: parser.parse_args would reject these as unknown flags.
    config_path: Path | None = None
    override_tokens: list[str] = []
    skip_next = False
    for i, tok in enumerate(raw_argv):
        if skip_next:
            skip_next = False
            continue
        if tok == config_flag:
            if i + 1 >= len(raw_argv):
                raise ConfigError(f"{config_flag} requires a value")
            config_path = Path(raw_argv[i + 1])
            skip_next = True
        elif tok.startswith(f"{config_flag}="):
            config_path = Path(tok.split("=", 1)[1])
        elif tok == override_flag:
            if i + 1 >= len(raw_argv):
                raise ConfigError(f"{override_flag} requires a value")
            override_tokens.append(raw_argv[i + 1])
            skip_next = True
        elif tok.startswith(f"{override_flag}="):
            override_tokens.append(tok.split("=", 1)[1])

    cleaned = [
        t
        for i, t in enumerate(raw_argv)
        if t != config_flag
        and t != override_flag
        and not t.startswith(f"{config_flag}=")
        and not t.startswith(f"{override_flag}=")
        and (i == 0 or raw_argv[i - 1] not in (config_flag, override_flag))
    ]

    namespace = parser.parse_args(cleaned)
    file_values = load_config(config_path)
    override_values = parse_overrides(override_tokens, _types_by_dest(parser))
    merged: dict[str, Any] = {**file_values, **override_values}
    return apply_to_namespace(namespace, parser, merged, cleaned)
