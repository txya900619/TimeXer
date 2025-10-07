#!/usr/bin/env python3

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd


def to_int_or_nan(value):
    try:
        return int(float(value))
    except Exception:
        return np.nan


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


def build_lot_dict(
    indicator_df: pd.DataFrame,
    metrology_df: pd.DataFrame,
) -> Dict[str, Dict[str, Any]]:
    # Prepare indicator: compute SN and keep all columns
    indicator_df = indicator_df.copy()
    if "SN" in indicator_df.columns:
        indicator_df["SN"] = indicator_df["SN"].apply(to_int_or_nan)
    else:
        indicator_df["SN"] = indicator_df["TABLEPOSITION"].apply(to_sn_or_nan)
    indicator_df = indicator_df.dropna(subset=["LOT_ID", "SN"])  # type: ignore[arg-type]
    indicator_df["SN"] = indicator_df["SN"].astype(int)

    # Sort by TABLEPOSITION within LOT for stable ordering
    if "TABLEPOSITION" in indicator_df.columns:
        indicator_df = indicator_df.sort_values(["LOT_ID", "TABLEPOSITION"])  # type: ignore[arg-type]

    # No SN range filtering here; assume inputs already filtered if needed

    # Prepare metrology: ensure required cols and types (no SN range filtering)
    for col in ["LOT_ID", "DATA_SN", "WAFER_SN", "WARP"]:
        if col not in metrology_df.columns:
            print(f"[ERROR] Metrology missing column: {col}")
            sys.exit(1)
    metrology_df = metrology_df.copy()
    # coerce numeric
    metrology_df["DATA_SN"] = metrology_df["DATA_SN"].apply(to_int_or_nan)
    metrology_df["WAFER_SN"] = metrology_df["WAFER_SN"].apply(to_int_or_nan)
    metrology_df = metrology_df.dropna(subset=["LOT_ID", "DATA_SN", "WAFER_SN"])  # type: ignore[arg-type]
    metrology_df["DATA_SN"] = metrology_df["DATA_SN"].astype(int)
    metrology_df["WAFER_SN"] = metrology_df["WAFER_SN"].astype(int)

    # Intersect LOT_IDs
    lots_indicator: Set[str] = set(indicator_df["LOT_ID"].astype(str).unique().tolist())
    lots_metrology: Set[str] = set(metrology_df["LOT_ID"].astype(str).unique().tolist())
    common_lots = sorted(lots_indicator & lots_metrology)
    print(f"[INFO] Common LOT_IDs: {len(common_lots)}")

    result: Dict[str, Dict[str, Any]] = {}

    # Pre-group for efficiency
    ind_groups = indicator_df.groupby("LOT_ID")
    met_groups = metrology_df.groupby("LOT_ID")

    for lot_id in common_lots:
        lot_str = str(lot_id)

        # Indicator: dict sn -> list of row dicts (preserve all columns)
        ind_map: Dict[int, List[Dict[str, Any]]] = {}
        if lot_id in ind_groups.groups:
            lot_ind_df = ind_groups.get_group(lot_id)
            for sn_val, sub_df in lot_ind_df.groupby("SN"):
                sn_int = int(sn_val)
                # Preserve all columns for each row
                ind_map[sn_int] = sub_df.to_dict(orient="records")

        # Metrology: dict sn -> [w1, w2, w3]
        met_map: Dict[int, List[Any]] = {}
        if lot_id in met_groups.groups:
            lot_met_df = met_groups.get_group(lot_id)
            for sn_val, sub_df in lot_met_df.groupby("DATA_SN"):
                sn_int = int(sn_val)
                warp_list = [None, None, None]
                for _, row in sub_df.iterrows():
                    wafer = (
                        int(row["WAFER_SN"]) if not pd.isna(row["WAFER_SN"]) else None
                    )
                    if wafer in (1, 2, 3):
                        warp_list[wafer - 1] = row["WARP"]
                met_map[sn_int] = warp_list

        result[lot_str] = {
            "indicator": ind_map,
            "metrology": met_map,
        }

    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build LOT→{indicator, metrology} dict from indicator/metrology CSVs. "
            "indicator: SN from TABLEPOSITION (//1000), sorted by TABLEPOSITION; "
            "metrology: sn→[warp_w1, warp_w2, warp_w3]."
        )
    )
    parser.add_argument(
        "--indicator-csv",
        nargs="+",
        required=True,
        help="Path(s) to indicator CSV file(s).",
    )
    parser.add_argument(
        "--metrology-csv",
        nargs="+",
        required=True,
        help="Path(s) to metrology CSV file(s).",
    )
    # No SN range filtering here; assume inputs are pre-filtered by prior steps
    parser.add_argument(
        "--output-json",
        required=True,
        help="Output JSON path to write the dict.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("[INFO] Reading indicator CSV(s)...")
    ind_df = read_and_concat_csvs(args.indicator_csv)
    print(f"[INFO] Indicator rows: {len(ind_df)}")

    print("[INFO] Reading metrology CSV(s)...")
    met_df = read_and_concat_csvs(args.metrology_csv)
    print(f"[INFO] Metrology rows: {len(met_df)}")

    lot_dict = build_lot_dict(ind_df, met_df)

    out_path = os.path.abspath(args.output_json)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(lot_dict, f, ensure_ascii=False)
    print(f"[INFO] Wrote JSON: {out_path}")


if __name__ == "__main__":
    main()
