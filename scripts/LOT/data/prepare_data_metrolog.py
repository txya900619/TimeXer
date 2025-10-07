#!/usr/bin/env python3

import argparse
import os
import sys
from typing import Iterable, List, Set

import numpy as np
import pandas as pd


def to_int_or_nan(value):
    try:
        # values may be like '12.0' in CSV
        return int(float(value))
    except Exception:
        return np.nan


def read_and_concat_csvs(paths: List[str]) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for p in paths:
        if not os.path.exists(p):
            print(f"[WARN] File not found: {p}")
            continue
        try:
            df = pd.read_csv(p)
            frames.append(df)
        except Exception as e:
            print(f"[ERROR] Failed to read {p}: {e}")
            sys.exit(1)
    if not frames:
        print("[ERROR] No readable CSV files provided.")
        sys.exit(1)
    return pd.concat(frames, ignore_index=True)


def validate_and_filter(
    df: pd.DataFrame,
    required_columns: Iterable[str],
    wafers_required: Iterable[int],
    sn_start_inclusive: int,
    sn_end_inclusive: int,
) -> pd.DataFrame:
    for col in required_columns:
        if col not in df.columns:
            print(f"[ERROR] Missing required column: {col}")
            sys.exit(1)

    # Keep all original columns; only use required columns for validation
    df = df.copy()

    # Drop rows with NaN in required columns
    before_drop = len(df)
    df = df.dropna(subset=list(required_columns))
    after_drop = len(df)
    print(
        f"[INFO] Dropped {before_drop - after_drop} rows with NaN in required columns."
    )

    # Normalize types
    df["DATA_SN"] = df["DATA_SN"].apply(to_int_or_nan)
    df["WAFER_SN"] = df["WAFER_SN"].apply(to_int_or_nan)
    # Re-drop rows where conversion failed
    before_drop2 = len(df)
    df = df.dropna(subset=["DATA_SN", "WAFER_SN"])  # type: ignore[arg-type]
    after_drop2 = len(df)
    print(
        f"[INFO] Dropped {before_drop2 - after_drop2} rows due to invalid DATA_SN/WAFER_SN."
    )

    df["DATA_SN"] = df["DATA_SN"].astype(int)
    df["WAFER_SN"] = df["WAFER_SN"].astype(int)

    required_sn: Set[int] = set(range(sn_start_inclusive, sn_end_inclusive + 1))
    wafers_required_set: Set[int] = set(wafers_required)

    # Filter LOT_IDs that satisfy: wafers 1,2,3 each has all DATA_SN in required range
    valid_lot_ids: List[str] = []

    # To speed up checks, pivot into groups
    grouped = df.groupby(["LOT_ID", "WAFER_SN"])  # type: ignore[arg-type]

    # Pre-compute per (LOT, wafer) sets of DATA_SN
    sn_sets = {
        (lot, wafer): set(sub_df["DATA_SN"].unique().tolist())
        for (lot, wafer), sub_df in grouped
    }

    all_lots: Set[str] = set(df["LOT_ID"].astype(str).unique().tolist())
    for lot in sorted(all_lots):
        wafers_present = {w for (lot_key, w) in sn_sets.keys() if lot_key == lot}
        if not wafers_required_set.issubset(wafers_present):
            continue
        ok = True
        for wafer in wafers_required_set:
            avail = sn_sets.get((lot, wafer), set())
            if not required_sn.issubset(avail):
                ok = False
                break
        if ok:
            valid_lot_ids.append(lot)

    print(
        f"[INFO] Valid LOT_ID count: {len(valid_lot_ids)} (from {len(all_lots)} total)."
    )

    filtered = df[df["LOT_ID"].astype(str).isin(valid_lot_ids)].copy()
    print(f"[INFO] Filtered rows: {len(filtered)} (from {len(df)} after cleaning).")
    return filtered


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Filter metrology data so that for each LOT_ID, wafers {1,2,3} each "
            "contain complete DATA_SN in [5, 297], and required fields have no NaN."
        )
    )
    parser.add_argument(
        "--input-csv",
        nargs="+",
        required=True,
        help="Path(s) to metrology CSV file(s). Multiple paths will be concatenated.",
    )
    parser.add_argument(
        "--output-csv",
        required=False,
        default=None,
        help=(
            "Output CSV path. If not provided, a file named "
            "'metrology_filtered_complete_5_297.csv' will be placed next to the first input."
        ),
    )
    parser.add_argument(
        "--sn-start",
        type=int,
        default=5,
        help="Inclusive start of DATA_SN range (default: 5)",
    )
    parser.add_argument(
        "--sn-end",
        type=int,
        default=297,
        help="Inclusive end of DATA_SN range (default: 297)",
    )
    parser.add_argument(
        "--wafers",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Wafer IDs that must be present and complete (default: 1 2 3)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not write output; only print statistics.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_paths = args.input_csv
    if args.output_csv is None:
        base_dir = os.path.dirname(os.path.abspath(input_paths[0]))
        args.output_csv = os.path.join(
            base_dir, f"metrology_filtered_complete_{args.sn_start}_{args.sn_end}.csv"
        )

    print("[INFO] Reading input CSV(s)...")
    df = read_and_concat_csvs(input_paths)
    print(f"[INFO] Loaded rows: {len(df)} from {len(input_paths)} file(s).")

    required_cols = ["LOT_ID", "DATA_SN", "WAFER_SN", "WARP"]
    filtered = validate_and_filter(
        df,
        required_columns=required_cols,
        wafers_required=args.wafers,
        sn_start_inclusive=args.sn_start,
        sn_end_inclusive=args.sn_end,
    )

    if args.dry_run:
        print("[DRY-RUN] Skipping write.")
        return

    out_path = os.path.abspath(args.output_csv)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    filtered.to_csv(out_path, index=False)
    print(f"[INFO] Wrote filtered CSV: {out_path}")


if __name__ == "__main__":
    main()
