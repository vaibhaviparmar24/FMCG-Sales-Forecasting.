"""Phase 5 - Step 1: load and validate the 14 original CSV files.

What this does (nothing is modified in data/raw/):
  1. Confirms the 14 expected files exist and match their SHA-256 checksums.
  2. Loads each file with an explicit schema (column names + data types).
  3. Checks: exact column names, parseable types/dates, missing values,
     duplicate keys, and every foreign-key relationship between tables.
  4. Writes outputs/preprocessing/raw_validation_checks.csv and raw_file_summary.csv.

Run from the project root:   python -m src.data.load_validate
Expected output: one PASS/FAIL line per check and "N passed, 0 failed".
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from src.utils.config import ROOT, load_config

# Expected schema: file -> {column: dtype}. Dates are read as strings and parsed explicitly.
SCHEMA: dict[str, dict[str, str]] = {
    "CATEGORY": {"category_id": "string", "category_name": "string"},
    "CHANNEL": {"channel_id": "string", "channel_name": "string"},
    "MARKETING_CHANNEL": {"channel_id": "string", "channel_name": "string", "channel_type": "string", "cost_tier": "string"},
    "PRODUCT": {"product_id": "string", "category_id": "string", "brand": "string", "sku_name": "string"},
    "STORE": {"store_id": "string", "store_city": "string", "store_state": "string", "store_type": "string"},
    "PROMOTION": {"promo_id": "string", "promo_type": "string", "start_date": "string", "end_date": "string", "discount_value": "float64"},
    "PRICE_CHANGE": {"product_id": "string", "year": "int64", "week": "int64", "unit_price": "float64"},
    "CUSTOMER": {"customer_id": "string", "signup_date": "string", "city": "string", "state": "string", "segment": "string", "status": "string"},
    "EXTERNAL_FACTOR": {"factor_id": "string", "store_id": "string", "factor_date": "string", "is_holiday": "boolean",
                        "temp_c": "float64", "rainfall_mm": "float64", "trend_index": "float64", "cpi_index": "float64",
                        "year": "int64", "week": "int64"},
    "SUPPORT_TICKET": {"ticket_id": "string", "customer_id": "string", "created_date": "string", "issue_type": "string",
                       "status": "string", "resolution_time_hr": "int64", "csat_score": "int64"},
    "CAMPAIGN_TOUCH": {"touch_id": "string", "customer_id": "string", "touch_date": "string", "channel": "string",
                       "campaign_name": "string", "outcome": "string"},
    "ORDER": {"order_id": "string", "customer_id": "string", "order_date": "string", "store_id": "string",
              "channel_id": "string", "payment_type": "string", "year": "int64", "week": "int64"},
    "ORDER_ITEM": {"order_item_id": "string", "order_id": "string", "product_id": "string", "promo_id": "string",
                   "quantity": "int64", "item_discount": "float64"},
    "SESSION": {"session_id": "string", "customer_id": "string", "session_start": "string", "session_duration_sec": "int64",
                "pages_viewed": "int64", "device": "string", "referrer": "string"},
}
# Date column -> exact format (audited in Phase 2; ORDER uses DD-MM-YYYY)
DATE_FORMATS = {
    ("PROMOTION", "start_date"): "%Y-%m-%d", ("PROMOTION", "end_date"): "%Y-%m-%d",
    ("CUSTOMER", "signup_date"): "%Y-%m-%d", ("EXTERNAL_FACTOR", "factor_date"): "%Y-%m-%d",
    ("SUPPORT_TICKET", "created_date"): "%Y-%m-%d", ("CAMPAIGN_TOUCH", "touch_date"): "%Y-%m-%d",
    ("ORDER", "order_date"): "%d-%m-%Y", ("SESSION", "session_start"): "%Y-%m-%d %H:%M:%S",
}
PRIMARY_KEYS = {"CATEGORY": ["category_id"], "CHANNEL": ["channel_id"], "MARKETING_CHANNEL": ["channel_id"],
                "PRODUCT": ["product_id"], "STORE": ["store_id"], "PROMOTION": ["promo_id"],
                "PRICE_CHANGE": ["product_id", "year", "week"], "CUSTOMER": ["customer_id"],
                "EXTERNAL_FACTOR": ["factor_id"], "SUPPORT_TICKET": ["ticket_id"], "CAMPAIGN_TOUCH": ["touch_id"],
                "ORDER": ["order_id"], "ORDER_ITEM": ["order_item_id"], "SESSION": ["session_id"]}
# Columns allowed to contain blanks (blank promo_id = no promotion, audited in Phase 2)
NULLABLE = {("ORDER_ITEM", "promo_id")}
FOREIGN_KEYS = [  # (child, child_col, parent, parent_col)
    ("PRODUCT", "category_id", "CATEGORY", "category_id"),
    ("ORDER", "customer_id", "CUSTOMER", "customer_id"),
    ("ORDER", "store_id", "STORE", "store_id"),
    ("ORDER", "channel_id", "CHANNEL", "channel_id"),
    ("ORDER_ITEM", "order_id", "ORDER", "order_id"),
    ("ORDER_ITEM", "product_id", "PRODUCT", "product_id"),
    ("ORDER_ITEM", "promo_id", "PROMOTION", "promo_id"),
    ("PRICE_CHANGE", "product_id", "PRODUCT", "product_id"),
    ("EXTERNAL_FACTOR", "store_id", "STORE", "store_id"),
    ("SUPPORT_TICKET", "customer_id", "CUSTOMER", "customer_id"),
    ("CAMPAIGN_TOUCH", "customer_id", "CUSTOMER", "customer_id"),
    ("CAMPAIGN_TOUCH", "channel", "MARKETING_CHANNEL", "channel_name"),
    ("SESSION", "customer_id", "CUSTOMER", "customer_id"),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(name: str, cfg: dict | None = None) -> pd.DataFrame:
    """Load one raw CSV with its explicit schema; dates parsed with their exact format."""
    cfg = cfg or load_config()
    path = ROOT / cfg["paths"]["raw"] / f"{name}.csv"
    df = pd.read_csv(path, dtype={c: t for c, t in SCHEMA[name].items() if t != "boolean"}, keep_default_na=False,
                     na_values={c: [""] for c in SCHEMA[name]})
    for c, t in SCHEMA[name].items():
        if t == "boolean":
            df[c] = df[c].map({"True": True, "False": False, True: True, False: False}).astype("boolean")
    for (f, c), fmt in DATE_FORMATS.items():
        if f == name:
            df[c] = pd.to_datetime(df[c], format=fmt)   # raises if any value does not match the format
    return df


def validate_all(cfg: dict | None = None, verbose: bool = True) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Load every file, run all checks. Returns (tables, checks, file_summary)."""
    cfg = cfg or load_config()
    raw_dir = ROOT / cfg["paths"]["raw"]
    checks: list[dict] = []

    def add(section, name, ok, detail=""):
        checks.append({"section": section, "check": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)})
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] {section:<12} {name}" + (f"  ({detail})" if detail else ""))

    # 1. files + checksums
    expected = {f"{n}.csv" for n in SCHEMA}
    present = {p.name for p in raw_dir.glob("*.csv")}
    add("files", "exactly the 14 expected CSV files", present == expected,
        f"missing={sorted(expected - present)}, unexpected={sorted(present - expected)}")
    sums = dict(line.split()[::-1] for line in (ROOT / cfg["paths"]["raw_checksums"]).read_text().splitlines() if line)
    bad = [n for n in expected if n in present and _sha256(raw_dir / n) != sums.get(n)]
    add("files", "SHA-256 checksums match (raw data unmodified)", not bad, ", ".join(bad))

    # 2. load with schema + column / type / null / key checks
    tables, summary = {}, []
    for name in SCHEMA:
        header = pd.read_csv(raw_dir / f"{name}.csv", nrows=0).columns.tolist()
        add("columns", f"{name}: column names and order", header == list(SCHEMA[name]), header if header != list(SCHEMA[name]) else "")
        try:
            df = load_raw(name, cfg)
            add("types", f"{name}: all values parse to the declared types/dates", True)
        except Exception as e:  # noqa: BLE001
            add("types", f"{name}: all values parse to the declared types/dates", False, e)
            continue
        tables[name] = df
        for c in df.columns:
            n_null = int(df[c].isna().sum())
            if (name, c) in NULLABLE:
                add("missing", f"{name}.{c}: blanks allowed (means 'no promotion')", True, f"{n_null:,} blanks")
            elif n_null:
                add("missing", f"{name}.{c}: no missing values", False, f"{n_null:,} missing")
        pk = PRIMARY_KEYS[name]
        dup = int(df.duplicated(pk).sum())
        add("keys", f"{name}: primary key {pk} unique", dup == 0, f"{dup} duplicates" if dup else "")
        summary.append({"file": f"{name}.csv", "rows": len(df), "columns": df.shape[1],
                        "missing_cells": int(df.isna().sum().sum()), "pk_duplicates": dup})
    add("missing", "no missing values outside ORDER_ITEM.promo_id",
        not any(c["section"] == "missing" and c["status"] == "FAIL" for c in checks))

    # 3. relationships
    for child, ccol, parent, pcol in FOREIGN_KEYS:
        vals = tables[child][ccol].dropna()
        orphans = int((~vals.isin(tables[parent][pcol])).sum())
        add("relations", f"{child}.{ccol} -> {parent}.{pcol}", orphans == 0, f"{orphans} orphans" if orphans else f"{len(vals):,} rows checked")

    # 4. value-range checks (audited facts, re-verified)
    oi, o = tables["ORDER_ITEM"], tables["ORDER"]
    add("values", "ORDER_ITEM.quantity in {1,2,3} and > 0", oi.quantity.between(1, 3).all())
    add("values", "ORDER_ITEM.item_discount >= 0", (oi.item_discount >= 0).all())
    add("values", "PRICE_CHANGE.unit_price > 0", (tables["PRICE_CHANGE"].unit_price > 0).all())
    p = tables["PROMOTION"]
    add("values", "PROMOTION end_date >= start_date", (p.end_date >= p.start_date).all())
    iso = o.order_date.dt.isocalendar()
    add("values", "ORDER year/week = ISO calendar of order_date",
        ((iso.year.astype(int) == o.year) & (iso.week.astype(int) == o.week)).all())
    add("values", "EXTERNAL_FACTOR dates are Sundays, one row per store-week",
        (tables["EXTERNAL_FACTOR"].factor_date.dt.day_of_week == 6).all()
        and not tables["EXTERNAL_FACTOR"].duplicated(["store_id", "factor_date"]).any())
    add("values", "ORDER_ITEM rows = 1,048,575 (Excel row limit, truncation confirmed in audit)", len(oi) == 1_048_575, f"{len(oi):,}")

    out = ROOT / cfg["paths"]["outputs"] / "preprocessing"
    out.mkdir(parents=True, exist_ok=True)
    checks_df, summary_df = pd.DataFrame(checks), pd.DataFrame(summary)
    checks_df.to_csv(out / "raw_validation_checks.csv", index=False)
    summary_df.to_csv(out / "raw_file_summary.csv", index=False)
    n_fail = int((checks_df.status == "FAIL").sum())
    if verbose:
        print(f"\nRaw validation: {len(checks_df) - n_fail} passed, {n_fail} failed")
    return tables, checks_df, summary_df


if __name__ == "__main__":
    validate_all()
