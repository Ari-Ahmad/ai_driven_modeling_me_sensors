"""Stage 04: remove non-repeating per-spectrum line artefacts."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal, sparse  # noqa: E402
from scipy.sparse import linalg as splinalg  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scientific multi-line artifact removal (v2) for noise spectra. "
            "Uses repeat-wise peak detection in log domain, combo-level systematic "
            "criterion, optional global line library, and log-domain inpainting."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path(__file__).resolve().parent
        / "out"
        / "artifcat_removal_noise"
        / "noise_spectra_cleaned_no_carrier_and_systematic_artifact_removed.csv",
        help="Input CSV (carrier removed + first-pass systematic removal).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path(__file__).resolve().parent
        / "out"
        / "artifcat_removal_noise"
        / "noise_spectra_cleaned_v2_multiline_removed.csv",
        help="Output cleaned CSV (v2).",
    )
    parser.add_argument(
        "--peak-audit-csv",
        type=Path,
        default=Path(__file__).resolve().parent
        / "out"
        / "artifcat_removal_noise"
        / "noise_spectra_v2_peak_audit.csv",
        help="Per-removed-peak audit CSV.",
    )
    parser.add_argument(
        "--line-library-csv",
        type=Path,
        default=Path(__file__).resolve().parent
        / "out"
        / "artifcat_removal_noise"
        / "noise_spectra_v2_line_library.csv",
        help="Detected line-library CSV (combo + global lines).",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path(__file__).resolve().parent
        / "out"
        / "artifcat_removal_noise"
        / "noise_spectra_v2_summary.csv",
        help="Per-combination summary CSV.",
    )
    parser.add_argument(
        "--metadata-json",
        type=Path,
        default=Path(__file__).resolve().parent
        / "out"
        / "artifcat_removal_noise"
        / "noise_spectra_v2_metadata.json",
        help="Metadata JSON with all parameters for reproducibility.",
    )
    parser.add_argument(
        "--delimiter",
        type=str,
        default=";",
        help="CSV delimiter.",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Optional subset of variants.",
    )
    parser.add_argument(
        "--voltages",
        nargs="*",
        type=float,
        default=None,
        help="Optional subset of voltages [V].",
    )
    parser.add_argument(
        "--freq-min-hz",
        type=float,
        default=1.0,
        help="Lower frequency for peak detection.",
    )
    parser.add_argument(
        "--freq-max-hz",
        type=float,
        default=50.0,
        help="Upper frequency for peak detection.",
    )
    parser.add_argument(
        "--baseline-kernel-bins",
        type=int,
        default=15,
        help="Median-filter kernel (bins) for local baseline in log domain.",
    )
    parser.add_argument(
        "--min-prominence-db",
        type=float,
        default=0.5,
        help="Minimum prominence (dB) for repeat-wise peak candidates.",
    )
    parser.add_argument(
        "--min-width-bins",
        type=float,
        default=1.0,
        help="Minimum peak width in bins.",
    )
    parser.add_argument(
        "--max-width-bins",
        type=float,
        default=8.0,
        help="Maximum peak width in bins.",
    )
    parser.add_argument(
        "--cluster-tol-hz",
        type=float,
        default=0.8,
        help="Frequency tolerance to cluster candidate peaks.",
    )
    parser.add_argument(
        "--min-repeat-hits",
        type=int,
        default=3,
        help="Min repeats (per combo) needed to call a line systematic.",
    )
    parser.add_argument(
        "--min-global-combos",
        type=int,
        default=10,
        help="Min combos needed for a global line in the library.",
    )
    parser.add_argument(
        "--local-search-hz",
        type=float,
        default=0.8,
        help="Around each target line, local search radius for per-repeat peak alignment.",
    )
    parser.add_argument(
        "--local-accept-db",
        type=float,
        default=2.5,
        help="Minimum local residual (dB) to remove a line in a specific repeat.",
    )
    parser.add_argument(
        "--default-half-width-hz",
        type=float,
        default=0.25,
        help="Fallback half-width for line masks if width estimate is unavailable.",
    )
    parser.add_argument(
        "--expand-bins",
        type=int,
        default=1,
        help="Extra bins on each side of every detected removal band.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full analysis but do not write output files.",
    )
    parser.add_argument(
        "--asls-lambda",
        type=float,
        default=1e5,
        help="AsLS smoothness lambda for noise-floor fit (higher => smoother).",
    )
    parser.add_argument(
        "--asls-p",
        type=float,
        default=0.3,
        help="AsLS asymmetry parameter p in (0,1). Typical 0.001..0.05.",
    )
    parser.add_argument(
        "--asls-iters",
        type=int,
        default=10,
        help="Number of AsLS reweighting iterations.",
    )
    parser.add_argument(
        "--post-savgol-window-bins",
        type=int,
        default=0,
        help="Optional Savitzky-Golay window after AsLS in log domain (0 disables).",
    )
    parser.add_argument(
        "--post-savgol-poly",
        type=int,
        default=2,
        help="Savitzky-Golay polynomial order (used if post-savgol-window-bins > 0).",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="Optional directory for diagnostic before/after plots (one per variant+voltage).",
    )
    return parser.parse_args()


def _sanitize_voltage(v: float) -> str:
    return f"{v:.6g}".replace(".", "p").replace("-", "m")


def _plot_multiline_diagnostic(
    plots_dir: Path,
    variant: str,
    voltage_idx: int,
    voltage_v: float,
    per_repeat: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    combo_targets: list[dict],
    global_lines: list[dict],
    freq_min_hz: float,
    freq_max_hz: float,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    eps = np.finfo(float).tiny
    fig, ax = plt.subplots(figsize=(8.8, 5.2))

    n_freq = len(per_repeat[0][1])
    raw_stack = np.zeros((len(per_repeat), n_freq), dtype=float)
    desp_stack = np.zeros((len(per_repeat), n_freq), dtype=float)
    floor_stack = np.zeros((len(per_repeat), n_freq), dtype=float)
    f_ref = per_repeat[0][1]

    for i, (rid, freq, raw, despiked, floor) in enumerate(per_repeat):
        raw_stack[i, :] = np.clip(raw, eps, None)
        desp_stack[i, :] = np.clip(despiked, eps, None)
        floor_stack[i, :] = np.clip(floor, eps, None)
        ax.semilogy(freq, raw_stack[i], color="tab:red", lw=0.5, alpha=0.25,
                    label="Raw input (repeats)" if i == 0 else None)
        ax.semilogy(freq, desp_stack[i], color="tab:blue", lw=0.5, alpha=0.25,
                    label="Despiked (repeats)" if i == 0 else None)

    ax.semilogy(f_ref, np.mean(raw_stack, axis=0), color="tab:red", lw=1.4, label="Raw mean")
    ax.semilogy(f_ref, np.mean(desp_stack, axis=0), color="tab:blue", lw=1.4, label="Despiked mean")
    ax.semilogy(f_ref, np.mean(floor_stack, axis=0), color="black", lw=2.0, label="AsLS floor")

    for line in combo_targets:
        ax.axvline(line["center_hz"], color="tab:orange", lw=0.9, alpha=0.7,
                   label="Combo line" if line is combo_targets[0] else None)
    for line in global_lines:
        ax.axvline(line["center_hz"], color="tab:green", lw=0.9, ls="--", alpha=0.7,
                   label="Global line" if line is global_lines[0] else None)

    ax.set_xscale("log")
    ax.set_xlim(left=max(freq_min_hz * 0.5, 0.1), right=freq_max_hz * 1.5)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Noise [V/sqrt(Hz)]")
    ax.set_title(
        f"{variant} | V={voltage_v:.6g} V | stage 3 "
        f"(combo lines: {len(combo_targets)}, global lines: {len(global_lines)})"
    )
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = (
        plots_dir
        / f"{variant}__vidx_{voltage_idx}__V_{_sanitize_voltage(voltage_v)}__multiline.png"
    )
    fig.savefig(out, dpi=130)
    plt.close(fig)


def _safe_kernel(n: int, req: int) -> int:
    k = max(3, int(req))
    if k % 2 == 0:
        k += 1
    if k > n:
        k = n if n % 2 == 1 else n - 1
    return max(3, k)


def _choose_noise_column(fieldnames: list[str]) -> str:
    if "noise_clean_v_per_sqrt_hz" in fieldnames:
        return "noise_clean_v_per_sqrt_hz"
    if "noise_v_per_sqrt_hz" in fieldnames:
        return "noise_v_per_sqrt_hz"
    raise ValueError("Input CSV must contain noise_clean_v_per_sqrt_hz or noise_v_per_sqrt_hz.")


def _detect_repeat_candidates(
    freq_hz: np.ndarray,
    noise: np.ndarray,
    freq_min_hz: float,
    freq_max_hz: float,
    baseline_kernel_bins: int,
    min_prom_db: float,
    min_width_bins: float,
    max_width_bins: float,
) -> tuple[list[dict], np.ndarray]:
    eps = np.finfo(float).tiny
    y = np.clip(noise.astype(float), eps, None)
    logy = np.log10(y)
    kernel = _safe_kernel(len(logy), baseline_kernel_bins)
    baseline = signal.medfilt(logy, kernel_size=kernel)
    residual = logy - baseline

    idx_band = np.flatnonzero((freq_hz >= freq_min_hz) & (freq_hz <= freq_max_hz))
    if len(idx_band) < 5:
        return [], residual

    res_band = residual[idx_band]
    peaks, props = signal.find_peaks(
        res_band,
        prominence=min_prom_db / 20.0,
        width=(min_width_bins, max_width_bins),
    )
    if len(peaks) == 0:
        return [], residual

    widths, _, left_ips, right_ips = signal.peak_widths(res_band, peaks, rel_height=0.5)
    axis = np.arange(len(idx_band), dtype=float)
    out: list[dict] = []
    for i, p in enumerate(peaks):
        gidx = int(idx_band[int(p)])
        left_global = float(np.interp(float(left_ips[i]), axis, idx_band.astype(float)))
        right_global = float(np.interp(float(right_ips[i]), axis, idx_band.astype(float)))
        li = int(max(0, np.floor(left_global)))
        ri = int(min(len(freq_hz) - 1, np.ceil(right_global)))
        if ri < li:
            ri = li

        out.append(
            {
                "peak_idx": gidx,
                "center_hz": float(freq_hz[gidx]),
                "left_idx": li,
                "right_idx": ri,
                "left_hz": float(freq_hz[li]),
                "right_hz": float(freq_hz[ri]),
                "width_bins": float(widths[i]),
                "width_hz": float(freq_hz[ri] - freq_hz[li]),
                "prom_db": float(props["prominences"][i] * 20.0),
                "residual_db": float(residual[gidx] * 20.0),
            }
        )
    return out, residual


def _cluster_by_frequency(items: list[dict], tol_hz: float) -> list[dict]:
    if not items:
        return []
    items_sorted = sorted(items, key=lambda x: x["center_hz"])
    clusters: list[dict] = []
    for item in items_sorted:
        best = None
        best_dist = None
        for i, cl in enumerate(clusters):
            d = abs(item["center_hz"] - cl["center_hz"])
            if d <= tol_hz and (best_dist is None or d < best_dist):
                best = i
                best_dist = d
        if best is None:
            clusters.append({"members": [item], "center_hz": float(item["center_hz"])})
        else:
            clusters[best]["members"].append(item)
            clusters[best]["center_hz"] = float(
                np.median([m["center_hz"] for m in clusters[best]["members"]])
            )
    return clusters


def _inpaint_log(noise: np.ndarray, mask: np.ndarray) -> np.ndarray:
    y = np.clip(noise.astype(float), np.finfo(float).tiny, None)
    if np.sum(mask) == 0 or np.sum(mask) == len(y):
        return y.copy()
    idx = np.arange(len(y), dtype=float)
    valid = ~mask
    logy = np.log(y)
    out = logy.copy()
    out[mask] = np.interp(idx[mask], idx[valid], logy[valid])
    return np.exp(out)


def _asls_log_floor(
    noise: np.ndarray,
    lam: float,
    p: float,
    n_iter: int,
    post_savgol_window_bins: int,
    post_savgol_poly: int,
) -> np.ndarray:
    y = np.log10(np.clip(noise.astype(float), np.finfo(float).tiny, None))
    n = len(y)
    if n < 5:
        return np.power(10.0, y)

    d = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    dt_d = (d.T @ d).tocsc()

    w = np.ones(n, dtype=float)
    lam = float(max(lam, 1e-12))
    p = float(min(max(p, 1e-6), 1.0 - 1e-6))
    n_iter = int(max(1, n_iter))

    z = y.copy()
    for _ in range(n_iter):
        w_mat = sparse.diags(w, 0, shape=(n, n), format="csc")
        z = splinalg.spsolve(w_mat + lam * dt_d, w * y)
        w = np.where(y > z, p, 1.0 - p)

    if post_savgol_window_bins and post_savgol_window_bins > 2:
        win = int(post_savgol_window_bins)
        if win % 2 == 0:
            win += 1
        if win >= n:
            win = n - 1 if n % 2 == 0 else n
        if win >= 3:
            poly = int(max(1, post_savgol_poly))
            poly = min(poly, win - 1)
            z = signal.savgol_filter(z, window_length=win, polyorder=poly, mode="interp")

    return np.power(10.0, z)


def _merge_targets(targets: list[dict], tol_hz: float) -> list[dict]:
    if not targets:
        return []
    merged: list[dict] = []
    for t in sorted(targets, key=lambda x: x["center_hz"]):
        if not merged:
            merged.append(dict(t))
            continue
        if abs(t["center_hz"] - merged[-1]["center_hz"]) <= tol_hz:
            merged[-1]["center_hz"] = float(np.mean([merged[-1]["center_hz"], t["center_hz"]]))
            merged[-1]["half_width_hz"] = float(
                max(merged[-1]["half_width_hz"], t["half_width_hz"])
            )
            merged[-1]["source"] = f"{merged[-1]['source']}+{t['source']}"
        else:
            merged.append(dict(t))
    return merged


def main() -> None:
    args = parse_args()
    if args.freq_max_hz < args.freq_min_hz:
        raise ValueError("--freq-max-hz must be >= --freq-min-hz")
    if args.min_repeat_hits < 1:
        raise ValueError("--min-repeat-hits must be >= 1")
    if args.min_global_combos < 1:
        raise ValueError("--min-global-combos must be >= 1")
    if not (0.0 < args.asls_p < 1.0):
        raise ValueError("--asls-p must be in (0,1)")
    if args.asls_iters < 1:
        raise ValueError("--asls-iters must be >= 1")

    with args.input_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=args.delimiter)
        fields = reader.fieldnames or []
        noise_col = _choose_noise_column(fields)
        required = {"variant", "voltage_idx", "voltage_v", "repeat_idx", "freq_hz", noise_col}
        missing = required.difference(fields)
        if missing:
            raise ValueError(f"Missing required input columns: {sorted(missing)}")

        variants_filter = set(args.variants) if args.variants else None
        voltages_filter = set(args.voltages) if args.voltages else None

        groups: dict[tuple[str, int, float], dict[int, list[dict]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for row in reader:
            variant = row["variant"]
            voltage_v = float(row["voltage_v"])
            if variants_filter is not None and variant not in variants_filter:
                continue
            if voltages_filter is not None and voltage_v not in voltages_filter:
                continue
            key = (variant, int(row["voltage_idx"]), voltage_v)
            rid = int(row["repeat_idx"])
            freq_idx_raw = (
                int(row["freq_idx_raw"])
                if "freq_idx_raw" in row and row["freq_idx_raw"].strip() != ""
                else -1
            )
            groups[key][rid].append(
                {
                    "freq_idx_raw": freq_idx_raw,
                    "freq_hz": float(row["freq_hz"]),
                    "noise_input": float(row[noise_col]),
                }
            )

    if not groups:
        raise RuntimeError("No matching rows found in input CSV.")

    # Pass 1: detect repeat-level candidates.
    combo_repeat_candidates: dict[tuple[str, int, float], dict[int, list[dict]]] = {}
    combo_repeat_residuals: dict[tuple[str, int, float], dict[int, np.ndarray]] = {}
    combo_repeat_data: dict[tuple[str, int, float], dict[int, dict]] = {}
    combo_lines: dict[tuple[str, int, float], list[dict]] = {}
    all_combo_line_points: list[dict] = []

    for key in sorted(groups.keys(), key=lambda k: (k[0], k[2], k[1])):
        rep_map = groups[key]
        combo_repeat_candidates[key] = {}
        combo_repeat_residuals[key] = {}
        combo_repeat_data[key] = {}
        flat_candidates: list[dict] = []

        for rid in sorted(rep_map.keys()):
            vals = sorted(rep_map[rid], key=lambda x: (x["freq_hz"], x["freq_idx_raw"]))
            freq = np.array([v["freq_hz"] for v in vals], dtype=float)
            noise = np.array([v["noise_input"] for v in vals], dtype=float)
            cands, residual = _detect_repeat_candidates(
                freq_hz=freq,
                noise=noise,
                freq_min_hz=args.freq_min_hz,
                freq_max_hz=args.freq_max_hz,
                baseline_kernel_bins=args.baseline_kernel_bins,
                min_prom_db=args.min_prominence_db,
                min_width_bins=args.min_width_bins,
                max_width_bins=args.max_width_bins,
            )
            for c in cands:
                c["repeat_idx"] = rid
                flat_candidates.append(c)
            combo_repeat_candidates[key][rid] = cands
            combo_repeat_residuals[key][rid] = residual
            combo_repeat_data[key][rid] = {"vals": vals, "freq": freq, "noise": noise}

        clusters = _cluster_by_frequency(flat_candidates, args.cluster_tol_hz)
        lines_for_combo: list[dict] = []
        for cl in clusters:
            reps = sorted(set(int(m["repeat_idx"]) for m in cl["members"]))
            if len(reps) < args.min_repeat_hits:
                continue
            widths = [m["width_hz"] for m in cl["members"] if m["width_hz"] > 0]
            half_width = (
                max(args.default_half_width_hz, float(np.median(widths)) / 2.0)
                if widths
                else args.default_half_width_hz
            )
            line = {
                "center_hz": float(cl["center_hz"]),
                "half_width_hz": float(half_width),
                "source": "combo",
                "hit_repeats": len(reps),
                "prom_db_median": float(np.median([m["prom_db"] for m in cl["members"]])),
            }
            lines_for_combo.append(line)
            all_combo_line_points.append(
                {
                    "combo_key": key,
                    "center_hz": line["center_hz"],
                    "hit_repeats": line["hit_repeats"],
                    "prom_db_median": line["prom_db_median"],
                    "half_width_hz": line["half_width_hz"],
                }
            )
        combo_lines[key] = lines_for_combo

    # Pass 2: build global line library from combo lines.
    global_lines: list[dict] = []
    global_clusters = _cluster_by_frequency(
        [
            {
                "center_hz": x["center_hz"],
                "half_width_hz": x["half_width_hz"],
                "hit_repeats": x["hit_repeats"],
                "prom_db_median": x["prom_db_median"],
                "combo_key": x["combo_key"],
            }
            for x in all_combo_line_points
        ],
        args.cluster_tol_hz,
    )
    for cl in global_clusters:
        combos = sorted(set(m["combo_key"] for m in cl["members"]))
        if len(combos) < args.min_global_combos:
            continue
        half_width = max(
            args.default_half_width_hz,
            float(np.median([m["half_width_hz"] for m in cl["members"] if m["half_width_hz"] > 0])),
        )
        global_lines.append(
            {
                "center_hz": float(cl["center_hz"]),
                "half_width_hz": float(half_width),
                "source": "global",
                "hit_combos": len(combos),
                "prom_db_median": float(np.median([m["prom_db_median"] for m in cl["members"]])),
            }
        )

    # Pass 3: apply removal using combo + global targets with local alignment.
    output_rows: list[list[str]] = []
    peak_audit_rows: list[list[str]] = []
    line_library_rows: list[list[str]] = []
    summary_rows: list[list[str]] = []

    out_header = [
        "variant",
        "voltage_idx",
        "voltage_v",
        "repeat_idx",
        "freq_idx_raw",
        "freq_hz",
        "noise_v_per_sqrt_hz",
        "noise_input_v_per_sqrt_hz",
        "noise_despiked_v_per_sqrt_hz",
        "noise_clean_v2_v_per_sqrt_hz",
        "is_artifact_bin_v2",
        "n_removed_peaks_repeat_v2",
    ]
    peak_audit_header = [
        "variant",
        "voltage_idx",
        "voltage_v",
        "repeat_idx",
        "target_source",
        "target_center_hz",
        "local_center_hz",
        "local_residual_db",
        "mask_left_hz",
        "mask_right_hz",
        "mask_left_idx",
        "mask_right_idx",
    ]
    line_lib_header = [
        "level",
        "variant",
        "voltage_idx",
        "voltage_v",
        "center_hz",
        "half_width_hz",
        "hit_count",
        "prominence_db_median",
    ]
    summary_header = [
        "variant",
        "voltage_idx",
        "voltage_v",
        "n_repeats",
        "n_combo_lines",
        "n_global_lines",
        "n_target_lines_after_merge",
        "n_removed_peaks_total",
        "n_bins_marked_total",
        "roughness_log_despiked",
        "roughness_log_floor",
    ]

    global_line_rows: list[list[str]] = []
    for line in global_lines:
        global_line_rows.append(
            [
                "global",
                "",
                "",
                "",
                f"{line['center_hz']:.12g}",
                f"{line['half_width_hz']:.12g}",
                str(line["hit_combos"]),
                f"{line['prom_db_median']:.12g}",
            ]
        )

    for key in sorted(groups.keys(), key=lambda k: (k[0], k[2], k[1])):
        variant, voltage_idx, voltage_v = key
        rep_map = combo_repeat_data[key]
        combo_targets = combo_lines.get(key, [])
        merged_targets = _merge_targets(combo_targets + global_lines, args.cluster_tol_hz / 2.0)

        for line in combo_targets:
            line_library_rows.append(
                [
                    "combo",
                    variant,
                    str(voltage_idx),
                    f"{voltage_v:.12g}",
                    f"{line['center_hz']:.12g}",
                    f"{line['half_width_hz']:.12g}",
                    str(line["hit_repeats"]),
                    f"{line['prom_db_median']:.12g}",
                ]
            )

        combo_removed_peaks = 0
        combo_bins_marked = 0
        combo_rough_despiked: list[float] = []
        combo_rough_floor: list[float] = []
        plot_traces: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        for rid in sorted(rep_map.keys()):
            freq = rep_map[rid]["freq"]
            noise = rep_map[rid]["noise"]
            vals = rep_map[rid]["vals"]
            residual = combo_repeat_residuals[key][rid]
            candidates = combo_repeat_candidates[key][rid]

            mask = np.zeros(len(freq), dtype=bool)
            removed_peaks_this_repeat = 0

            for tgt in merged_targets:
                idx_search = np.flatnonzero(np.abs(freq - tgt["center_hz"]) <= args.local_search_hz)
                if len(idx_search) == 0:
                    continue

                local_idx = int(idx_search[np.argmax(residual[idx_search])])
                local_res_db = float(residual[local_idx] * 20.0)
                if local_res_db < args.local_accept_db:
                    continue

                # Prefer repeat-specific width estimate from nearest candidate.
                nearest = None
                nearest_d = None
                for c in candidates:
                    d = abs(c["center_hz"] - freq[local_idx])
                    if nearest_d is None or d < nearest_d:
                        nearest = c
                        nearest_d = d

                if (
                    nearest is not None
                    and nearest_d is not None
                    and nearest_d <= args.cluster_tol_hz
                ):
                    half_width_hz = max(
                        args.default_half_width_hz,
                        float(nearest["width_hz"]) / 2.0,
                    )
                else:
                    half_width_hz = float(tgt["half_width_hz"])

                left_hz = float(freq[local_idx] - half_width_hz)
                right_hz = float(freq[local_idx] + half_width_hz)
                li = int(np.searchsorted(freq, left_hz, side="left"))
                ri = int(np.searchsorted(freq, right_hz, side="right") - 1)
                li = max(0, min(li, len(freq) - 1))
                ri = max(0, min(ri, len(freq) - 1))
                if ri < li:
                    ri = li

                li = max(0, li - args.expand_bins)
                ri = min(len(freq) - 1, ri + args.expand_bins)
                mask[li : ri + 1] = True
                removed_peaks_this_repeat += 1

                peak_audit_rows.append(
                    [
                        variant,
                        str(voltage_idx),
                        f"{voltage_v:.12g}",
                        str(rid),
                        tgt["source"],
                        f"{tgt['center_hz']:.12g}",
                        f"{freq[local_idx]:.12g}",
                        f"{local_res_db:.12g}",
                        f"{freq[li]:.12g}",
                        f"{freq[ri]:.12g}",
                        str(li),
                        str(ri),
                    ]
                )

            despiked = _inpaint_log(noise, mask)
            floor = _asls_log_floor(
                noise=despiked,
                lam=args.asls_lambda,
                p=args.asls_p,
                n_iter=args.asls_iters,
                post_savgol_window_bins=args.post_savgol_window_bins,
                post_savgol_poly=args.post_savgol_poly,
            )
            plot_traces.append((rid, freq, noise, despiked, floor))

            log_desp = np.log10(np.clip(despiked, np.finfo(float).tiny, None))
            log_floor = np.log10(np.clip(floor, np.finfo(float).tiny, None))
            if len(log_desp) > 2:
                combo_rough_despiked.append(float(np.mean(np.abs(np.diff(log_desp, n=2)))))
                combo_rough_floor.append(float(np.mean(np.abs(np.diff(log_floor, n=2)))))

            combo_removed_peaks += removed_peaks_this_repeat
            combo_bins_marked += int(np.sum(mask))

            for i in range(len(freq)):
                output_rows.append(
                    [
                        variant,
                        str(voltage_idx),
                        f"{voltage_v:.12g}",
                        str(rid),
                        str(vals[i]["freq_idx_raw"]),
                        f"{freq[i]:.12g}",
                        f"{floor[i]:.12g}",
                        f"{noise[i]:.12g}",
                        f"{despiked[i]:.12g}",
                        f"{floor[i]:.12g}",
                        "1" if mask[i] else "0",
                        str(removed_peaks_this_repeat),
                    ]
                )

        summary_rows.append(
            [
                variant,
                str(voltage_idx),
                f"{voltage_v:.12g}",
                str(len(rep_map)),
                str(len(combo_targets)),
                str(len(global_lines)),
                str(len(merged_targets)),
                str(combo_removed_peaks),
                str(combo_bins_marked),
                f"{float(np.mean(combo_rough_despiked)):.12g}" if combo_rough_despiked else "",
                f"{float(np.mean(combo_rough_floor)):.12g}" if combo_rough_floor else "",
            ]
        )

        if args.plots_dir is not None and not args.dry_run and plot_traces:
            _plot_multiline_diagnostic(
                plots_dir=Path(args.plots_dir),
                variant=variant,
                voltage_idx=voltage_idx,
                voltage_v=voltage_v,
                per_repeat=plot_traces,
                combo_targets=combo_targets,
                global_lines=global_lines,
                freq_min_hz=float(args.freq_min_hz),
                freq_max_hz=float(args.freq_max_hz),
            )

    line_library_rows.extend(global_line_rows)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_csv": str(args.input_csv),
        "outputs": {
            "output_csv": str(args.output_csv),
            "peak_audit_csv": str(args.peak_audit_csv),
            "line_library_csv": str(args.line_library_csv),
            "summary_csv": str(args.summary_csv),
            "metadata_json": str(args.metadata_json),
        },
        "filters": {"variants": args.variants, "voltages": args.voltages},
        "parameters": {
            "freq_min_hz": args.freq_min_hz,
            "freq_max_hz": args.freq_max_hz,
            "baseline_kernel_bins": args.baseline_kernel_bins,
            "min_prominence_db": args.min_prominence_db,
            "min_width_bins": args.min_width_bins,
            "max_width_bins": args.max_width_bins,
            "cluster_tol_hz": args.cluster_tol_hz,
            "min_repeat_hits": args.min_repeat_hits,
            "min_global_combos": args.min_global_combos,
            "local_search_hz": args.local_search_hz,
            "local_accept_db": args.local_accept_db,
            "default_half_width_hz": args.default_half_width_hz,
            "expand_bins": args.expand_bins,
            "asls_lambda": args.asls_lambda,
            "asls_p": args.asls_p,
            "asls_iters": args.asls_iters,
            "post_savgol_window_bins": args.post_savgol_window_bins,
            "post_savgol_poly": args.post_savgol_poly,
        },
        "results": {
            "rows_output": len(output_rows),
            "rows_peak_audit": len(peak_audit_rows),
            "rows_line_library": len(line_library_rows),
            "rows_summary": len(summary_rows),
        },
    }

    if not args.dry_run:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)

        with args.output_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=args.delimiter)
            w.writerow(out_header)
            w.writerows(output_rows)

        with args.peak_audit_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=args.delimiter)
            w.writerow(peak_audit_header)
            w.writerows(peak_audit_rows)

        with args.line_library_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=args.delimiter)
            w.writerow(line_lib_header)
            w.writerows(line_library_rows)

        with args.summary_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=args.delimiter)
            w.writerow(summary_header)
            w.writerows(summary_rows)

        with args.metadata_json.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    print("Input CSV:", args.input_csv)
    print("Combinations processed:", len(summary_rows))
    print("Output rows:", len(output_rows))
    print("Peak-audit rows:", len(peak_audit_rows))
    print("Combo/global line rows:", len(line_library_rows))
    print(
        "Key params:",
        f"prom={args.min_prominence_db} dB, min_repeat_hits={args.min_repeat_hits}, "
        f"min_global_combos={args.min_global_combos}, local_accept={args.local_accept_db} dB, "
        f"asls_lambda={args.asls_lambda:g}, asls_p={args.asls_p:g}, asls_iters={args.asls_iters}",
    )
    if args.dry_run:
        print("Dry-run: no files written")
    else:
        print("Saved cleaned v2 CSV:", args.output_csv)
        print("Saved peak audit CSV:", args.peak_audit_csv)
        print("Saved line library CSV:", args.line_library_csv)
        print("Saved summary CSV:", args.summary_csv)
        print("Saved metadata JSON:", args.metadata_json)


if __name__ == "__main__":
    main()
