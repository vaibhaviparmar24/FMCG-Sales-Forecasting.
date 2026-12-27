"""Phase 2 - Dataset audit, part A: per-file profiling.

Reads every raw CSV as text (no type coercion) so that invalid values are
visible, then reports shape, inferred types, missing values, duplicates,
key uniqueness and date parsing for each file.
Outputs: outputs/audit/tables/file_profile.csv, column_profile.csv
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs" / "audit" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

# Primary key and date columns per file (from header inspection)
SPEC = {
    "CATEGORY": ("category_id", []),
    "CHANNEL": ("channel_id", []),
    "MARKETING_CHANNEL": ("channel_id", []),
    "PRODUCT": ("product_id", []),
    "STORE": ("store_id", []),
    "PROMOTION": ("promo_id", ["start_date", "end_date"]),
    "PRICE_CHANGE": (None, []),
    "CUSTOMER": ("customer_id", ["signup_date"]),
    "EXTERNAL_FACTOR": ("factor_id", ["factor_date"]),
    "SUPPORT_TICKET": ("ticket_id", ["created_date"]),
    "CAMPAIGN_TOUCH": ("touch_id", ["touch_date"]),
    "ORDER": ("order_id", ["order_date"]),
    "ORDER_ITEM": ("order_item_id", []),
    "SESSION": ("session_id", ["session_start"]),
}

def date_format_mix(s: pd.Series) -> dict:
    """Classify the textual date patterns present in a column."""
    s = s.dropna().astype(str)
    pats = {
        "YYYY-MM-DD": s.str.fullmatch(r"\d{4}-\d{2}-\d{2}"),
        "YYYY-MM-DD hh:mm:ss": s.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"),
        "DD-MM-YYYY": s.str.fullmatch(r"\d{2}-\d{2}-\d{4}"),
        "DD/MM/YYYY": s.str.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}"),
    }
    out = {k: int(v.sum()) for k, v in pats.items() if v.sum() > 0}
    other = len(s) - sum(out.values())
    if other:
        out["other"] = int(other)
    return out

def parse_dates(s: pd.Series) -> pd.Series:
    s = s.astype("string")
    iso = pd.to_datetime(s.where(s.str.match(r"^\d{4}-")), errors="coerce", format="mixed")
    dmy = pd.to_datetime(s.where(s.str.match(r"^\d{2}-\d{2}-\d{4}$")), errors="coerce", format="%d-%m-%Y")
    return iso.fillna(dmy)

file_rows, col_rows = [], []
for name, (pk, dcols) in SPEC.items():
    df = pd.read_csv(RAW / f"{name}.csv", dtype=str, keep_default_na=False, na_values=[""])
    typed = pd.read_csv(RAW / f"{name}.csv")
    rec = {
        "file": f"{name}.csv",
        "rows": len(df),
        "columns": df.shape[1],
        "full_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_rows_excl_pk": int(df.drop(columns=[pk]).duplicated().sum()) if pk else None,
        "primary_key": pk,
        "pk_duplicates": int(df[pk].duplicated().sum()) if pk else None,
        "cells_missing": int(df.isna().sum().sum()),
    }
    for d in dcols:
        parsed = parse_dates(df[d])
        rec[f"{d}_formats"] = str(date_format_mix(df[d]))
        rec[f"{d}_min"] = str(parsed.min())
        rec[f"{d}_max"] = str(parsed.max())
        rec[f"{d}_unparseable"] = int(parsed.isna().sum() - df[d].isna().sum())
    file_rows.append(rec)
    for c in df.columns:
        col = typed[c]
        r = {
            "file": name, "column": c, "dtype": str(col.dtype),
            "missing": int(df[c].isna().sum()),
            "missing_pct": round(100 * df[c].isna().mean(), 3),
            "unique": int(df[c].nunique()),
            "example": df[c].dropna().iloc[0] if df[c].notna().any() else None,
        }
        if pd.api.types.is_numeric_dtype(col):
            r.update(min=col.min(), max=col.max(), mean=round(col.mean(), 4),
                     negatives=int((col < 0).sum()), zeros=int((col == 0).sum()))
        elif df[c].nunique() <= 12:
            r["values"] = str(df[c].value_counts(dropna=False).to_dict())
        col_rows.append(r)
    print(f"profiled {name}: {df.shape}")

pd.DataFrame(file_rows).to_csv(OUT / "file_profile.csv", index=False)
pd.DataFrame(col_rows).to_csv(OUT / "column_profile.csv", index=False)
print("done")
