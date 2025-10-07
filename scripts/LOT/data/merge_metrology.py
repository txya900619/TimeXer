#!/usr/bin/env python3
"""
Merge multiple metrology CSV files and add 4 to the DATA_SN column.

Usage:
  python merge_metrology.py \
    -o /mnt/md0/user_wayne/TimeXer/TS_project/0704/metrology_merged_20250101_20250501.csv \
    /mnt/md0/user_wayne/TimeXer/TS_project/0704/metrology_20250101.csv \
    /mnt/md0/user_wayne/TimeXer/TS_project/0704/metrology_20250201.csv \
    /mnt/md0/user_wayne/TimeXer/TS_project/0704/metrology_20250301.csv \
    /mnt/md0/user_wayne/TimeXer/TS_project/0704/metrology_20250401.csv \
    /mnt/md0/user_wayne/TimeXer/TS_project/0704/metrology_20250501.csv

If no input files are provided, the script will default to scanning the current
directory for files matching "metrology_*.csv" and will merge them in
alphanumeric order.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from typing import List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge metrology CSVs and add 4 to DATA_SN column."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Paths to input CSV files. If omitted, defaults to metrology_*.csv in the current directory.",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=False,
        default="metrology_merged.csv",
        help="Path to output merged CSV (default: metrology_merged.csv in CWD)",
    )
    return parser.parse_args()


def try_add_four(value: Optional[str]) -> Optional[str]:
    """Return value + 4 if numeric, otherwise the original value.

    - Empty or None stays as-is
    - Integer-like strings become integer strings after adding 4
    - Float-like strings become float strings after adding 4
    """
    if value is None:
        return value
    s = value.strip()
    if s == "":
        return value

    # Try integer first
    try:
        # Accept + or - prefixed integers
        if s.startswith(("+", "-")):
            int_val = int(s)
        else:
            # Allow leading zeros; int() handles them fine
            int_val = int(s)
        return str(int_val + 4)
    except ValueError:
        pass

    # Try float next
    try:
        float_val = float(s)
        result = float_val + 4.0
        # Format: avoid scientific notation for common magnitudes
        # Keep default string conversion which is usually fine
        return "%s" % result
    except ValueError:
        # Non-numeric, return original
        return value


def resolve_input_files(cli_inputs: List[str]) -> List[str]:
    if cli_inputs:
        files = cli_inputs
    else:
        files = sorted(glob.glob("metrology_*.csv"))

    # De-duplicate while preserving order
    seen = set()
    unique_files: List[str] = []
    for f in files:
        abs_f = os.path.abspath(f)
        if abs_f not in seen:
            seen.add(abs_f)
            unique_files.append(abs_f)
    return unique_files


def merge_files(input_files: List[str], output_file: str) -> None:
    if not input_files:
        print("No input files specified or found.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(output_file)) or ".", exist_ok=True)

    total_rows_written = 0
    fieldnames: Optional[List[str]] = None

    with open(output_file, "w", newline="", encoding="utf-8") as out_fp:
        writer: Optional[csv.DictWriter] = None

        for idx, input_path in enumerate(input_files):
            if not os.path.isfile(input_path):
                print(
                    f"[WARN] Input file not found, skipping: {input_path}",
                    file=sys.stderr,
                )
                continue

            # Use utf-8-sig to gracefully handle potential BOMs
            with open(input_path, "r", newline="", encoding="utf-8-sig") as in_fp:
                reader = csv.DictReader(in_fp)

                if reader.fieldnames is None:
                    print(
                        f"[WARN] No header detected in {input_path}, skipping.",
                        file=sys.stderr,
                    )
                    continue

                if "DATA_SN" not in reader.fieldnames:
                    print(
                        f"[ERROR] DATA_SN column not found in {input_path}. Columns: {reader.fieldnames}",
                        file=sys.stderr,
                    )
                    sys.exit(2)

                if fieldnames is None:
                    fieldnames = list(reader.fieldnames)
                    writer = csv.DictWriter(out_fp, fieldnames=fieldnames)
                    writer.writeheader()
                else:
                    # Optionally, warn if headers differ
                    if list(reader.fieldnames) != fieldnames:
                        print(
                            f"[WARN] Header mismatch in {input_path}. Using header from first file.",
                            file=sys.stderr,
                        )

                assert writer is not None  # for type-checkers

                rows_this_file = 0
                for row in reader:
                    # Update DATA_SN
                    original = row.get("DATA_SN")
                    row["DATA_SN"] = try_add_four(original)
                    writer.writerow(row)
                    rows_this_file += 1
                total_rows_written += rows_this_file
                print(f"Merged {rows_this_file} rows from {input_path}")

    print(f"Done. Wrote {total_rows_written} rows to {output_file}")


def main() -> None:
    args = parse_args()
    input_files = resolve_input_files(args.inputs)
    if not input_files:
        print("No input files found.", file=sys.stderr)
        sys.exit(1)

    # Print a quick summary of the files being merged
    print("Merging files (in order):")
    for f in input_files:
        print(f" - {f}")
    print(f"Output: {os.path.abspath(args.output)}")

    merge_files(input_files, args.output)


if __name__ == "__main__":
    main()






