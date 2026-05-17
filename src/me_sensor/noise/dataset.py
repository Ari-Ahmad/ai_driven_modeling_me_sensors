"""Dataset definition and CSV loader for the noise surrogate."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Dataset:
    """Long-form noise dataset, one row per (variant, voltage, frequency) sample.

    All arrays have the same length and are aligned by index: row ``i``
    refers to a single measurement at ``(variant[i], voltage_v[i], freq_hz[i])``
    with target value ``target_linear[i]``. ``bias_field_mt[i]`` is the
    signed bias field decoded from the variant string, ``voltage_idx[i]``
    is the original 1-based index that addresses the voltage axis in the
    raw MAT file, and ``group_keys[i]`` is the tuple used for grouped
    train/val/test splitting.
    """

    variant: np.ndarray
    bias_field_mt: np.ndarray
    voltage_idx: np.ndarray
    voltage_v: np.ndarray
    freq_hz: np.ndarray
    target_linear: np.ndarray
    group_keys: list[tuple[str, ...]]


def _safe_float(val: str) -> float:
    return float(val) if val is not None and val != "" else float("nan")


def parse_bias_field_mt_from_variant(variant: str) -> float:
    """Parse strings like ``exp_data_0075`` -> ``-0.075`` mT.

    Examples: ``exp_data_0075`` -> -0.075, ``exp_data_01`` -> -0.1,
    ``exp_data_0125`` -> -0.125. A single leading zero is treated as
    the decimal marker; the result is always negative.
    """
    text = str(variant).strip()
    token = text.split("_")[-1]
    digits = "".join(ch for ch in token if ch.isdigit())
    if not digits:
        raise ValueError(f"Could not parse bias field from variant '{variant}'.")
    frac_digits = digits[1:] if len(digits) > 1 and digits[0] == "0" else digits
    magnitude = 0.0 if frac_digits == "" else float(f"0.{frac_digits}")
    return -magnitude


def load_dataset(
    csv_path: Path, delimiter: str, target_col: str, group_cols: Sequence[str]
) -> Dataset:
    """Read the 1/f-fit CSV into a :class:`Dataset`.

    Rows with a non-finite target, voltage, or frequency are dropped
    silently. The bias field is decoded from the ``variant`` column via
    :func:`parse_bias_field_mt_from_variant`, so the input does not need
    to carry a bias column.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    variants: list[str] = []
    bias_field_mt: list[float] = []
    voltage_idx: list[str] = []
    voltage_v: list[float] = []
    freq_hz: list[float] = []
    target: list[float] = []
    group_keys: list[tuple[str, ...]] = []

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        fieldnames = reader.fieldnames or []
        required = {"variant", "voltage_idx", "voltage_v", "freq_hz", target_col}
        missing = required.difference(fieldnames)
        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}. Available: {fieldnames}"
            )
        for c in group_cols:
            if c not in fieldnames:
                raise ValueError(f"Group column '{c}' not found in CSV. Available: {fieldnames}")

        for row in reader:
            t = _safe_float(row[target_col])
            v = _safe_float(row["voltage_v"])
            fr = _safe_float(row["freq_hz"])
            if not np.isfinite(t) or not np.isfinite(v) or not np.isfinite(fr):
                continue

            variant_val = row["variant"]
            b_mt = parse_bias_field_mt_from_variant(variant_val)
            variants.append(variant_val)
            bias_field_mt.append(b_mt)
            voltage_idx.append(row["voltage_idx"])
            voltage_v.append(v)
            freq_hz.append(fr)
            target.append(t)
            group_keys.append(tuple(row[c] for c in group_cols))

    if not target:
        raise ValueError("No usable rows after filtering NaN/empty values.")

    return Dataset(
        variant=np.asarray(variants, dtype=object),
        bias_field_mt=np.asarray(bias_field_mt, dtype=np.float64),
        voltage_idx=np.asarray(voltage_idx, dtype=object),
        voltage_v=np.asarray(voltage_v, dtype=np.float64),
        freq_hz=np.asarray(freq_hz, dtype=np.float64),
        target_linear=np.asarray(target, dtype=np.float64),
        group_keys=group_keys,
    )


def exclude_variants_from_dataset(
    ds: Dataset,
    exclude_variants: Sequence[str] | None,
) -> tuple[Dataset, list[str]]:
    exclude_set = set(str(v) for v in (exclude_variants or []))
    if not exclude_set:
        return ds, []

    variant_list = [str(v) for v in ds.variant.tolist()]
    present = set(variant_list)
    missing = sorted(exclude_set.difference(present))

    keep_mask = np.array([v not in exclude_set for v in variant_list], dtype=bool)
    if not np.any(keep_mask):
        raise ValueError("All rows were removed by --exclude-variants.")

    kept_group_keys = [ds.group_keys[i] for i in np.flatnonzero(keep_mask).tolist()]
    filtered = Dataset(
        variant=ds.variant[keep_mask],
        bias_field_mt=ds.bias_field_mt[keep_mask],
        voltage_idx=ds.voltage_idx[keep_mask],
        voltage_v=ds.voltage_v[keep_mask],
        freq_hz=ds.freq_hz[keep_mask],
        target_linear=ds.target_linear[keep_mask],
        group_keys=kept_group_keys,
    )
    return filtered, missing


def build_forced_test_mask_from_operating_points(
    ds: Dataset,
    required_ops: Sequence[tuple[float, float]],
    required_freq_hz: float | None,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Boolean mask flagging rows that match one of ``required_ops``.

    Each entry of ``required_ops`` is a ``(|bias_mT|, voltage_V)`` pair
    that must end up in the test split. Bias is matched in absolute
    value, so callers don't have to track its sign convention. If
    ``required_freq_hz`` is set, only rows at that exact frequency are
    eligible. Returns the mask plus the list of operating points that
    were not found anywhere in the dataset.
    """
    n = len(ds.variant)
    mask = np.zeros(n, dtype=bool)
    if not required_ops:
        return mask, []

    found = [False] * len(required_ops)
    for i in range(n):
        if required_freq_hz is not None and not np.isclose(
            float(ds.freq_hz[i]), float(required_freq_hz), rtol=1e-9, atol=1e-12
        ):
            continue
        bias_abs = abs(float(ds.bias_field_mt[i]))
        voltage = float(ds.voltage_v[i])
        for j, (req_bias, req_voltage) in enumerate(required_ops):
            if np.isclose(bias_abs, req_bias, rtol=1e-9, atol=1e-12) and np.isclose(
                voltage, req_voltage, rtol=1e-9, atol=1e-12
            ):
                mask[i] = True
                found[j] = True

    missing = [required_ops[j] for j, ok in enumerate(found) if not ok]
    return mask, missing
