#!/usr/bin/env python3

import argparse
import os
import sys
from typing import Iterable, List, Set

import numpy as np
import pandas as pd


def to_sn_or_nan(value):
    try:
        return int(float(value) // 1000)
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
    sn_start_inclusive: int,
    sn_end_inclusive: int,
) -> pd.DataFrame:
    for col in required_columns:
        if col not in df.columns:
            print(f"[ERROR] Missing required column: {col}")
            sys.exit(1)

    # Keep at least these columns; retain others for output
    df = df.copy()

    # Convert TABLEPOSITION -> SN
    before_rows = len(df)
    df["SN"] = df["TABLEPOSITION"].apply(to_sn_or_nan)
    df = df.dropna(subset=["LOT_ID", "SN"])  # type: ignore[arg-type]
    print(
        f"[INFO] Dropped {before_rows - len(df)} rows due to missing LOT_ID/SN after conversion."
    )

    df["SN"] = df["SN"].astype(int)

    # Restrict rows to SN range to reduce noise
    sn_min = sn_start_inclusive
    sn_max = sn_end_inclusive
    in_range_mask = (df["SN"] >= sn_min) & (df["SN"] <= sn_max)
    df = df[in_range_mask]

    required_sn: Set[int] = set(range(sn_start_inclusive, sn_end_inclusive + 1))

    # Determine valid LOT_IDs with complete SN coverage
    lot_to_sn = df.groupby("LOT_ID")["SN"].apply(lambda s: set(s.unique().tolist()))
    valid_lot_ids: List[str] = [
        lot for lot, sn_set in lot_to_sn.items() if required_sn.issubset(sn_set)
    ]

    print(
        f"[INFO] Valid LOT_ID count: {len(valid_lot_ids)} (from {lot_to_sn.size} total)."
    )

    filtered = df[df["LOT_ID"].astype(str).isin(valid_lot_ids)].copy()
    print(f"[INFO] Filtered rows: {len(filtered)} (from {len(df)} after cleaning).")
    return filtered


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Indicator preprocessing: convert TABLEPOSITION to SN=//1000 and keep only LOT_IDs "
            "that have complete SN coverage in [5, 297]."
        )
    )
    parser.add_argument(
        "--input-csv",
        nargs="+",
        required=True,
        help="Path(s) to indicator CSV file(s). Multiple paths will be concatenated.",
    )
    parser.add_argument(
        "--output-csv",
        required=False,
        default=None,
        help=(
            "Output CSV path. If not provided, a file named "
            "'indicator_filtered_complete_5_297.csv' will be placed next to the first input."
        ),
    )
    parser.add_argument(
        "--sn-start",
        type=int,
        default=5,
        help="Inclusive start of SN range (default: 5)",
    )
    parser.add_argument(
        "--sn-end",
        type=int,
        default=297,
        help="Inclusive end of SN range (default: 297)",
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
            base_dir, f"indicator_filtered_complete_{args.sn_start}_{args.sn_end}.csv"
        )

    print("[INFO] Reading input CSV(s)...")
    df = read_and_concat_csvs(input_paths)
    print(f"[INFO] Loaded rows: {len(df)} from {len(input_paths)} file(s).")

    required_cols = ["LOT_ID", "TABLEPOSITION"]
    filtered = validate_and_filter(
        df,
        required_columns=required_cols,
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
