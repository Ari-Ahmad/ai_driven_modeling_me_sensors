"""Stage 03: remove narrow spikes that repeat across operating points."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Remove systematic moving artifact peaks from cleaned noise spectra "
            "(after carrier removal). Keeps raw values and writes cleaned values + audit log."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path(__file__).resolve().parent
        / "out"
        / "artifcat_removal_noise"
        / "noise_spectra_cleaned_no_carrier_0_to_1_hz.csv",
        help="Input CSV (carrier-removed).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path(__file__).resolve().parent
        / "out"
        / "artifcat_removal_noise"
        / "noise_spectra_cleaned_no_carrier_and_systematic_artifact_removed.csv",
        help="Output cleaned CSV.",
    )
    parser.add_argument(
        "--audit-csv",
        type=Path,
        default=Path(__file__).resolve().parent
        / "out"
        / "artifcat_removal_noise"
        / "noise_spectra_systematic_artifact_audit.csv",
        help="Audit CSV with repeat-level detection and removal decisions.",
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
        "--search-min-hz",
        type=float,
        default=10.0,
        help="Lower bound of artifact search band.",
    )
    parser.add_argument(
        "--search-max-hz",
        type=float,
        default=45.0,
        help="Upper bound of artifact search band.",
    )
    parser.add_argument(
        "--min-prominence-db",
        type=float,
        default=8.0,
        help="Minimum peak prominence in dB (amplitude dB) for candidate detection.",
    )
    parser.add_argument(
        "--cluster-tol-hz",
        type=float,
        default=1.0,
        help="Frequency tolerance to cluster repeat-wise candidates into one systematic peak.",
    )
    parser.add_argument(
        "--min-systematic-repeats",
        type=int,
        default=3,
        help="Minimum repeats (out of 5) required to mark artifact as systematic.",
    )
    parser.add_argument(
        "--default-half-width-hz",
        type=float,
        default=0.4,
        help="Fallback half-width if peak-width estimate is too small or unavailable.",
    )
    parser.add_argument(
        "--expand-bins",
        type=int,
        default=1,
        help="Extra bins added left/right around detected artifact window.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="Optional directory for diagnostic before/after plots (one per variant+voltage).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run analysis and print summary without writing files.",
    )
    return parser.parse_args()


def _sanitize_voltage(v: float) -> str:
    return f"{v:.6g}".replace(".", "p").replace("-", "m")


def _plot_systematic_diagnostic(
    plots_dir: Path,
    variant: str,
    voltage_idx: int,
    voltage_v: float,
    per_repeat: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    systematic_detected: bool,
    systematic_left: float | None,
    systematic_right: float | None,
    systematic_center: float | None,
    search_min_hz: float,
    search_max_hz: float,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    eps = np.finfo(float).tiny
    fig, ax = plt.subplots(figsize=(8.8, 5.2))

    n_freq = len(per_repeat[0][1])
    raw_stack = np.zeros((len(per_repeat), n_freq), dtype=float)
    clean_stack = np.zeros((len(per_repeat), n_freq), dtype=float)
    f_ref = per_repeat[0][1]

    for i, (rid, freq, raw, clean) in enumerate(per_repeat):
        raw_stack[i, :] = np.clip(raw, eps, None)
        clean_stack[i, :] = np.clip(clean, eps, None)
        ax.semilogy(freq, raw_stack[i], color="tab:red", lw=0.6, alpha=0.30,
                    label="Raw (repeats)" if i == 0 else None)
        ax.semilogy(freq, clean_stack[i], color="tab:blue", lw=0.6, alpha=0.30,
                    label="Cleaned (repeats)" if i == 0 else None)

    ax.semilogy(f_ref, np.mean(raw_stack, axis=0), color="tab:red", lw=1.6, label="Raw mean")
    ax.semilogy(f_ref, np.mean(clean_stack, axis=0), color="tab:blue", lw=1.6, label="Cleaned mean")

    ax.axvspan(search_min_hz, search_max_hz, color="gray", alpha=0.08,
               label=f"Search band {search_min_hz:g}-{search_max_hz:g} Hz")
    if systematic_detected and systematic_left is not None and systematic_right is not None:
        ax.axvspan(systematic_left, systematic_right, color="tab:orange", alpha=0.30,
                   label=f"Removed: {systematic_left:.2f}-{systematic_right:.2f} Hz")
        if systematic_center is not None:
            ax.axvline(systematic_center, color="tab:orange", lw=1.0, ls="--")

    ax.set_xscale("log")
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Noise [V/sqrt(Hz)]")
    flag = "systematic peak removed" if systematic_detected else "no systematic peak"
    ax.set_title(f"{variant} | V={voltage_v:.6g} V | stage 2 ({flag})")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = (
        plots_dir
        / f"{variant}__vidx_{voltage_idx}__V_{_sanitize_voltage(voltage_v)}__systematic.png"
    )
    fig.savefig(out, dpi=130)
    plt.close(fig)


def _safe_float(value: str | float, default: float = np.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _detect_candidate(
    freq_hz: np.ndarray,
    noise: np.ndarray,
    search_min_hz: float,
    search_max_hz: float,
    min_prom_db: float,
):
    mask = (freq_hz >= search_min_hz) & (freq_hz <= search_max_hz)
    search_idx = np.flatnonzero(mask)
    if search_idx.size < 5:
        return None

    y = np.clip(noise.astype(float), np.finfo(float).tiny, None)
    log10_y = np.log10(y)
    sub = log10_y[search_idx]

    peaks, props = signal.find_peaks(sub, prominence=min_prom_db / 20.0)
    if peaks.size == 0:
        return None

    best = int(np.argmax(props["prominences"]))
    peak_local = int(peaks[best])
    peak_idx = int(search_idx[peak_local])
    prom_db = float(props["prominences"][best] * 20.0)

    widths, _, left_ips, right_ips = signal.peak_widths(sub, [peak_local], rel_height=0.5)
    local_axis = np.arange(search_idx.size, dtype=float)
    left_g = float(np.interp(float(left_ips[0]), local_axis, search_idx.astype(float)))
    right_g = float(np.interp(float(right_ips[0]), local_axis, search_idx.astype(float)))
    left_idx = int(max(0, np.floor(left_g)))
    right_idx = int(min(len(freq_hz) - 1, np.ceil(right_g)))
    if right_idx < left_idx:
        right_idx = left_idx

    width_hz = float(freq_hz[right_idx] - freq_hz[left_idx])
    return {
        "peak_idx": peak_idx,
        "center_hz": float(freq_hz[peak_idx]),
        "left_idx": left_idx,
        "right_idx": right_idx,
        "left_hz": float(freq_hz[left_idx]),
        "right_hz": float(freq_hz[right_idx]),
        "width_hz": width_hz,
        "prom_db": prom_db,
    }


def _cluster_candidates(candidates: list[dict], tol_hz: float):
    if not candidates:
        return None

    clusters: list[dict] = []
    for cand in sorted(candidates, key=lambda c: c["center_hz"]):
        best_idx = None
        best_dist = None
        for i, cl in enumerate(clusters):
            dist = abs(cand["center_hz"] - cl["center_hz"])
            if dist <= tol_hz and (best_dist is None or dist < best_dist):
                best_idx = i
                best_dist = dist
        if best_idx is None:
            clusters.append({"members": [cand], "center_hz": cand["center_hz"]})
        else:
            clusters[best_idx]["members"].append(cand)
            clusters[best_idx]["center_hz"] = float(
                np.mean([m["center_hz"] for m in clusters[best_idx]["members"]])
            )

    return max(
        clusters,
        key=lambda cl: (
            len(cl["members"]),
            float(np.sum([m["prom_db"] for m in cl["members"]])),
        ),
    )


def _inpaint_log_domain(noise: np.ndarray, artifact_mask: np.ndarray) -> np.ndarray:
    y = np.clip(noise.astype(float), np.finfo(float).tiny, None)
    if artifact_mask.sum() == 0:
        return y.copy()
    if artifact_mask.sum() == len(y):
        return y.copy()

    idx = np.arange(len(y), dtype=float)
    valid = ~artifact_mask
    logy = np.log(y)
    out = logy.copy()
    out[artifact_mask] = np.interp(idx[artifact_mask], idx[valid], logy[valid])
    return np.exp(out)


def _fmt_optional(x: float | None) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return f"{float(x):.12g}"


def main() -> None:
    args = parse_args()
    if args.search_max_hz < args.search_min_hz:
        raise ValueError("--search-max-hz must be >= --search-min-hz")
    if args.min_systematic_repeats < 1:
        raise ValueError("--min-systematic-repeats must be >= 1")

    groups: dict[tuple[str, int, float], dict[int, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )

    with args.input_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=args.delimiter)
        required = {
            "variant",
            "voltage_idx",
            "voltage_v",
            "repeat_idx",
            "freq_idx_raw",
            "freq_hz",
            "noise_v_per_sqrt_hz",
        }
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required input columns: {sorted(missing)}")

        for row in reader:
            variant = row["variant"]
            if args.variants and variant not in args.variants:
                continue
            voltage_idx = int(row["voltage_idx"])
            voltage_v = float(row["voltage_v"])
            repeat_idx = int(row["repeat_idx"])
            groups[(variant, voltage_idx, voltage_v)][repeat_idx].append(
                {
                    "freq_idx_raw": int(row["freq_idx_raw"]),
                    "freq_hz": float(row["freq_hz"]),
                    "noise": float(row["noise_v_per_sqrt_hz"]),
                }
            )

    if not groups:
        raise RuntimeError("No matching rows found in input CSV.")

    output_rows: list[list[str]] = []
    audit_rows: list[list[str]] = []

    output_header = [
        "variant",
        "voltage_idx",
        "voltage_v",
        "repeat_idx",
        "freq_idx_raw",
        "freq_hz",
        "noise_v_per_sqrt_hz",
        "noise_raw_v_per_sqrt_hz",
        "noise_clean_v_per_sqrt_hz",
        "is_artifact_bin",
        "artifact_detected_for_combo",
        "artifact_center_hz",
        "artifact_left_hz",
        "artifact_right_hz",
    ]
    audit_header = [
        "variant",
        "voltage_idx",
        "voltage_v",
        "repeat_idx",
        "candidate_found",
        "candidate_center_hz",
        "candidate_prominence_db",
        "candidate_left_hz",
        "candidate_right_hz",
        "systematic_detected",
        "repeats_in_systematic_cluster",
        "systematic_center_hz",
        "systematic_left_hz",
        "systematic_right_hz",
        "repeat_artifact_removed",
    ]

    combo_count = 0
    combo_with_systematic = 0
    total_bins_marked = 0

    for combo_key in sorted(groups.keys(), key=lambda k: (k[0], k[2], k[1])):
        variant, voltage_idx, voltage_v = combo_key
        repeat_rows = groups[combo_key]
        repeat_ids = sorted(repeat_rows.keys())
        combo_count += 1

        per_repeat_data: dict[int, dict] = {}
        candidates = []
        for rid in repeat_ids:
            rows = sorted(repeat_rows[rid], key=lambda r: r["freq_idx_raw"])
            freq = np.array([r["freq_hz"] for r in rows], dtype=float)
            noise = np.array([r["noise"] for r in rows], dtype=float)

            cand = _detect_candidate(
                freq_hz=freq,
                noise=noise,
                search_min_hz=args.search_min_hz,
                search_max_hz=args.search_max_hz,
                min_prom_db=args.min_prominence_db,
            )
            if cand is not None:
                cand = dict(cand)
                cand["repeat_idx"] = rid
                candidates.append(cand)

            per_repeat_data[rid] = {
                "rows": rows,
                "freq": freq,
                "noise": noise,
                "candidate": cand,
            }

        cluster = _cluster_candidates(candidates, args.cluster_tol_hz)
        systematic_detected = False
        repeats_in_cluster = 0
        systematic_center = None
        systematic_left = None
        systematic_right = None
        cluster_member_by_repeat: dict[int, dict] = {}

        if cluster is not None:
            repeats_in_cluster = len(cluster["members"])
            if repeats_in_cluster >= args.min_systematic_repeats:
                systematic_detected = True
                combo_with_systematic += 1
                widths = [m["width_hz"] for m in cluster["members"] if m["width_hz"] > 0]
                median_half_width = (
                    float(np.median(widths)) / 2.0 if widths else args.default_half_width_hz
                )
                half_width = max(args.default_half_width_hz, median_half_width)
                systematic_center = float(cluster["center_hz"])
                systematic_left = systematic_center - half_width
                systematic_right = systematic_center + half_width
                cluster_member_by_repeat = {m["repeat_idx"]: m for m in cluster["members"]}

        plot_repeat_traces: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []

        for rid in repeat_ids:
            data = per_repeat_data[rid]
            rows = data["rows"]
            freq = data["freq"]
            noise_raw = data["noise"]
            cand = data["candidate"]

            artifact_mask = np.zeros(len(freq), dtype=bool)
            repeat_removed = False

            if systematic_detected:
                repeat_removed = True
                if rid in cluster_member_by_repeat:
                    m = cluster_member_by_repeat[rid]
                    left_idx = int(m["left_idx"])
                    right_idx = int(m["right_idx"])
                else:
                    left_idx = int(np.searchsorted(freq, systematic_left, side="left"))
                    right_idx = int(np.searchsorted(freq, systematic_right, side="right") - 1)
                    left_idx = max(0, min(left_idx, len(freq) - 1))
                    right_idx = max(0, min(right_idx, len(freq) - 1))
                    if right_idx < left_idx:
                        right_idx = left_idx

                left_idx = max(0, left_idx - args.expand_bins)
                right_idx = min(len(freq) - 1, right_idx + args.expand_bins)
                artifact_mask[left_idx : right_idx + 1] = True

            noise_clean = _inpaint_log_domain(noise_raw, artifact_mask)
            total_bins_marked += int(np.sum(artifact_mask))
            plot_repeat_traces.append((rid, freq, noise_raw, noise_clean))

            for i, row in enumerate(rows):
                output_rows.append(
                    [
                        variant,
                        str(voltage_idx),
                        f"{voltage_v:.12g}",
                        str(rid),
                        str(row["freq_idx_raw"]),
                        f"{freq[i]:.12g}",
                        f"{noise_clean[i]:.12g}",
                        f"{noise_raw[i]:.12g}",
                        f"{noise_clean[i]:.12g}",
                        "1" if artifact_mask[i] else "0",
                        "1" if systematic_detected else "0",
                        _fmt_optional(systematic_center),
                        _fmt_optional(systematic_left),
                        _fmt_optional(systematic_right),
                    ]
                )

            audit_rows.append(
                [
                    variant,
                    str(voltage_idx),
                    f"{voltage_v:.12g}",
                    str(rid),
                    "1" if cand is not None else "0",
                    _fmt_optional(cand["center_hz"] if cand else None),
                    _fmt_optional(cand["prom_db"] if cand else None),
                    _fmt_optional(cand["left_hz"] if cand else None),
                    _fmt_optional(cand["right_hz"] if cand else None),
                    "1" if systematic_detected else "0",
                    str(repeats_in_cluster),
                    _fmt_optional(systematic_center),
                    _fmt_optional(systematic_left),
                    _fmt_optional(systematic_right),
                    "1" if repeat_removed else "0",
                ]
            )

        if args.plots_dir is not None and not args.dry_run and plot_repeat_traces:
            _plot_systematic_diagnostic(
                plots_dir=Path(args.plots_dir),
                variant=variant,
                voltage_idx=voltage_idx,
                voltage_v=voltage_v,
                per_repeat=plot_repeat_traces,
                systematic_detected=systematic_detected,
                systematic_left=systematic_left,
                systematic_right=systematic_right,
                systematic_center=systematic_center,
                search_min_hz=float(args.search_min_hz),
                search_max_hz=float(args.search_max_hz),
            )

    if not args.dry_run:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="", encoding="utf-8") as f_out:
            writer = csv.writer(f_out, delimiter=args.delimiter)
            writer.writerow(output_header)
            writer.writerows(output_rows)

        with args.audit_csv.open("w", newline="", encoding="utf-8") as f_audit:
            writer = csv.writer(f_audit, delimiter=args.delimiter)
            writer.writerow(audit_header)
            writer.writerows(audit_rows)

    print("Input CSV:", args.input_csv)
    if args.variants:
        print("Variants filter:", ", ".join(args.variants))
    print(
        "Search band [Hz]:",
        f"{args.search_min_hz:g} to {args.search_max_hz:g}",
        "| Min prominence [dB]:",
        f"{args.min_prominence_db:g}",
    )
    print(
        "Systematic criteria:",
        f"cluster_tol={args.cluster_tol_hz:g} Hz, min_repeats={args.min_systematic_repeats}",
    )
    print("Combinations processed:", combo_count)
    print("Combinations with systematic artifact:", combo_with_systematic)
    print("Total bins marked as artifact:", total_bins_marked)
    print("Output rows:", len(output_rows))
    print("Audit rows:", len(audit_rows))
    if args.dry_run:
        print("Dry-run: no files written")
    else:
        print("Saved cleaned CSV:", args.output_csv)
        print("Saved audit CSV:", args.audit_csv)


if __name__ == "__main__":
    main()
