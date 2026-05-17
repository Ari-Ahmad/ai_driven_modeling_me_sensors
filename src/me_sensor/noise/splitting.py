"""Train/val/test splitting for the noise surrogate.

Pure index- and group-key arithmetic -- no Dataset, torch, or sklearn --
imported by both ``noise/train.py`` and ``noise/learning_curve.py``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def split_counts(n: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    if n < 3:
        raise ValueError(f"Need at least 3 samples/groups for train/val/test split, got {n}.")
    if any(r < 0 for r in ratios):
        raise ValueError("Split ratios must be non-negative.")
    total = sum(ratios)
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {total}.")

    raw = [r * n for r in ratios]
    base = [int(math.floor(x)) for x in raw]
    frac = [x - b for x, b in zip(raw, base)]
    remain = n - sum(base)

    for idx in np.argsort(frac)[::-1][:remain]:
        base[int(idx)] += 1

    # Ensure each split gets at least one sample if possible.
    for i in range(3):
        if base[i] == 0:
            donor = int(np.argmax(base))
            if base[donor] <= 1:
                raise ValueError("Could not allocate non-empty train/val/test splits.")
            base[donor] -= 1
            base[i] += 1

    return base[0], base[1], base[2]


def split_counts_two(n: int, ratios: tuple[float, float]) -> tuple[int, int]:
    if n < 2:
        raise ValueError(f"Need at least 2 samples/groups for train/val split, got {n}.")
    if any(r < 0 for r in ratios):
        raise ValueError("Split ratios must be non-negative.")
    total = sum(ratios)
    if total <= 0:
        raise ValueError("At least one of train/val ratio must be > 0.")

    raw = [r / total * n for r in ratios]
    base = [int(math.floor(x)) for x in raw]
    frac = [x - b for x, b in zip(raw, base)]
    remain = n - sum(base)
    for idx in np.argsort(frac)[::-1][:remain]:
        base[int(idx)] += 1

    for i in range(2):
        if base[i] == 0:
            donor = int(np.argmax(base))
            if base[donor] <= 1:
                raise ValueError("Could not allocate non-empty train/val splits.")
            base[donor] -= 1
            base[i] += 1

    return base[0], base[1]


def make_splits(
    n_rows: int,
    variants: Sequence[str],
    group_keys: Sequence[tuple[str, ...]],
    split_mode: str,
    ratios: tuple[float, float, float],
    seed: int,
    test_only_variants: Sequence[str] | None = None,
    forced_test_mask_extra: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(train, val, test)`` index arrays for ``n_rows`` samples.

    ``split_mode`` selects between independent rows (``"row"``) and
    grouped splits (``"group"``) where rows sharing a ``group_keys``
    tuple stay together. Forced test rows -- variants in
    ``test_only_variants`` and any rows flagged by
    ``forced_test_mask_extra`` -- are guaranteed to land in the test
    split; the train/val budget is shrunk to absorb them when needed.
    """
    rng = np.random.default_rng(seed)
    all_idx = np.arange(n_rows, dtype=int)

    forced_test_mask = np.zeros(n_rows, dtype=bool)
    forced_set = set(test_only_variants or [])
    if forced_set:
        for i, v in enumerate(variants):
            if str(v) in forced_set:
                forced_test_mask[i] = True
        if not np.any(forced_test_mask):
            raise ValueError(
                f"None of --test-only-variants {sorted(forced_set)} were found in the dataset."
            )
    if forced_test_mask_extra is not None:
        extra = np.asarray(forced_test_mask_extra, dtype=bool)
        if extra.shape != (n_rows,):
            raise ValueError(
                f"forced_test_mask_extra shape mismatch: expected {(n_rows,)}, got {extra.shape}"
            )
        forced_test_mask |= extra

    if not np.any(forced_test_mask):
        if split_mode == "row":
            idx = all_idx.copy()
            rng.shuffle(idx)
            n_tr, n_va, n_te = split_counts(n_rows, ratios)
            i1 = n_tr
            i2 = n_tr + n_va
            return np.sort(idx[:i1]), np.sort(idx[i1:i2]), np.sort(idx[i2:])

        unique_groups = sorted(set(group_keys))
        n_groups = len(unique_groups)
        n_tr_g, n_va_g, n_te_g = split_counts(n_groups, ratios)
        g = np.arange(n_groups)
        rng.shuffle(g)

        g_tr = set(unique_groups[i] for i in g[:n_tr_g])
        g_va = set(unique_groups[i] for i in g[n_tr_g : n_tr_g + n_va_g])
        g_te = set(unique_groups[i] for i in g[n_tr_g + n_va_g :])

        idx_tr: list[int] = []
        idx_va: list[int] = []
        idx_te: list[int] = []
        for i, key in enumerate(group_keys):
            if key in g_tr:
                idx_tr.append(i)
            elif key in g_va:
                idx_va.append(i)
            elif key in g_te:
                idx_te.append(i)
            else:
                raise RuntimeError("Unexpected group assignment.")

        return np.asarray(idx_tr), np.asarray(idx_va), np.asarray(idx_te)

    idx_forced_test = all_idx[forced_test_mask]
    idx_remaining = all_idx[~forced_test_mask]

    if split_mode == "row":
        # Keep forced rows inside the global split budget whenever possible.
        n_tr_tgt, n_va_tgt, n_te_tgt = split_counts(n_rows, ratios)
        idx = idx_remaining.copy()
        rng.shuffle(idx)

        n_forced = len(idx_forced_test)
        n_extra_test = max(0, n_te_tgt - n_forced)
        n_extra_test = min(n_extra_test, len(idx))

        idx_extra_test = idx[:n_extra_test]
        idx_after_test = idx[n_extra_test:]

        if n_forced <= n_te_tgt:
            n_tr = n_tr_tgt
            n_va = n_va_tgt
        else:
            # If forced rows exceed target test size, keep all forced rows in test and
            # split the remaining rows only between train/val.
            n_tr, n_va = split_counts_two(len(idx_after_test), (ratios[0], ratios[1]))

        i1 = n_tr
        i2 = n_tr + n_va
        idx_train = idx_after_test[:i1]
        idx_val = idx_after_test[i1:i2]
        idx_test = np.concatenate([idx_forced_test, idx_extra_test])
        return np.sort(idx_train), np.sort(idx_val), np.sort(idx_test)

    # Group holdout mode (for test-only variants): remaining data is split train/val.
    idx_test = idx_forced_test
    n_tr_rem, n_va_rem = split_counts_two(len(idx_remaining), (ratios[0], ratios[1]))
    unique_groups = sorted({group_keys[i] for i in idx_remaining.tolist()})
    n_groups = len(unique_groups)
    n_tr_g, n_va_g = split_counts_two(n_groups, (ratios[0], ratios[1]))
    g = np.arange(n_groups)
    rng.shuffle(g)

    g_tr = set(unique_groups[i] for i in g[:n_tr_g])
    g_va = set(unique_groups[i] for i in g[n_tr_g : n_tr_g + n_va_g])

    idx_tr: list[int] = []
    idx_va: list[int] = []
    for i in idx_remaining.tolist():
        key = group_keys[i]
        if key in g_tr:
            idx_tr.append(i)
        elif key in g_va:
            idx_va.append(i)
        else:
            raise RuntimeError("Unexpected group assignment.")

    return np.asarray(idx_tr), np.asarray(idx_va), np.sort(idx_test)
