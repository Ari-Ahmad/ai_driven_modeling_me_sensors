"""Generic CLI-string parsers shared by every surrogate.

Domain-specific wrappers (``parse_hidden_layers``, ``parse_group_cols``)
stay next to their trainer so error messages can name the actual flag.
All parsers here treat ``None`` and empty input as an empty list rather
than raising.
"""

from __future__ import annotations


def parse_csv_list(text: str | None) -> list[str]:
    if text is None:
        return []
    return [part.strip() for part in str(text).split(",") if part.strip()]


def parse_float_list(text: str | None) -> list[float]:
    return [float(p) for p in parse_csv_list(text)]


def parse_int_list(text: str | None) -> list[int]:
    return [int(p) for p in parse_csv_list(text)]


def parse_operating_points(text: str | None) -> list[tuple[float, float]]:
    """Parse ``bias:voltage`` pairs like ``"5:2.0, 10:3.5"``.

    The bias is stored as ``abs(bias)`` because its sign isn't meaningful
    for the operating-point lookup the noise surrogate does.
    """
    out: list[tuple[float, float]] = []
    for part in parse_csv_list(text):
        seg = [x.strip() for x in part.split(":")]
        if len(seg) != 2:
            raise ValueError(
                f"operating-point entries must use bias:voltage pairs, got '{part}'."
            )
        bias_mt = abs(float(seg[0]))
        voltage_v = float(seg[1])
        out.append((bias_mt, voltage_v))
    return out
