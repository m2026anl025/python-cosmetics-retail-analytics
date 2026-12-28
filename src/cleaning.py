"""Cleaning routines for the cosmetics retail extract.

The raw files arrive as an uncleaned operational extract: mixed-case labels,
several date formats, duplicate rows, internal test accounts and a handful of
impossible values. Every fix applied here is recorded in an audit table so the
cleaning decisions stay visible and reproducible.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

GENDER_MAP = {
    "f": "Female", "female": "Female",
    "m": "Male", "male": "Male",
    "o": "Other", "other": "Other", "non-binary": "Non-binary",
}
STATUS_MAP = {
    "delivered": "Delivered",
    "returned": "Returned",
    "cancelled": "Cancelled", "canceled": "Cancelled",
}
CITY_MAP = {"bombay": "Mumbai", "bangalore": "Bengaluru"}
CATEGORY_MAP = {"skin care": "Skincare", "skincare": "Skincare"}


def _dates(series: pd.Series) -> pd.Series:
    """Parse the mixed ISO / DD-MM-YYYY / DD/MM/YYYY date formats."""
    return pd.to_datetime(series, format="mixed", dayfirst=True, errors="coerce")


def _title(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.title()


def load_raw(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    tables = {}
    for name in ["customers", "products", "orders", "order_items", "reviews"]:
        tables[name] = pd.read_csv(data_dir / f"{name}.csv", low_memory=False)
    # web_events is a large behavioural log and is optional for this project.
    web_path = data_dir / "web_events.csv"
    if web_path.exists():
        tables["web_events"] = pd.read_csv(web_path, low_memory=False)
    return tables


def clean_all(raw: dict[str, pd.DataFrame]):
    """Return (clean tables, audit DataFrame)."""
    audit: list[dict] = []

    def note(table, issue, rows, fix):
        audit.append({"table": table, "issue": issue, "rows_affected": int(rows), "fix": fix})

    # ---------------------------------------------------------------- customers
    c = raw["customers"].copy()
    n = c.duplicated().sum()
    c = c.drop_duplicates()
    note("customers", "Exact duplicate rows", n, "Dropped")

    test = c["customer_id"].astype(str).str.startswith("T")
    note("customers", "Internal test accounts (ID starts with T)", test.sum(),
         "Removed, together with their orders")
    test_ids = set(c.loc[test, "customer_id"])
    c = c.loc[~test].copy()

    raw_gender = c["gender"].astype("string").str.strip().str.lower()
    c["gender"] = raw_gender.map(GENDER_MAP)
    note("customers", "Gender in 13 spellings/casings (F, FEMALE, f, ...)",
         raw_gender.notna().sum(), "Mapped to Female / Male / Other / Non-binary")
    note("customers", "Missing gender", c["gender"].isna().sum(), "Left missing")

    bad_age = c["age"].notna() & ~c["age"].between(10, 100)
    note("customers", "Impossible ages (-1, 0, 150, 999)", bad_age.sum(), "Set to missing")
    c.loc[bad_age, "age"] = np.nan
    note("customers", "Missing age", c["age"].isna().sum(), "Left missing; median-imputed only inside the model")

    city_key = c["city"].astype("string").str.strip().str.lower()
    renamed = city_key.isin(CITY_MAP).sum()
    c["city"] = city_key.map(lambda x: CITY_MAP.get(x, x.title() if isinstance(x, str) else x))
    note("customers", "City aliases / casing (Bombay, Bangalore, MUMBAI)", renamed,
         "Standardised to Mumbai / Bengaluru / title case")

    c["skin_type"] = _title(c["skin_type"])
    note("customers", "Missing skin type", c["skin_type"].isna().sum(), "Left missing")

    c["signup_date"] = _dates(c["signup_date"])
    c["loyalty_join_date"] = _dates(c["loyalty_join_date"])
    c["is_loyalty_member"] = c["loyalty_join_date"].notna()
    c["email_opt_in"] = (c["email_opt_in"].astype("string").str.strip().str.lower()
                         .map({"true": True, "false": False}))

    # ----------------------------------------------------------------- products
    p = raw["products"].copy()
    mrp_text = p["mrp"].astype(str).str.contains("₹|,", regex=True).sum()
    p["mrp"] = pd.to_numeric(p["mrp"].astype(str).str.replace(r"[₹,]", "", regex=True),
                             errors="coerce")
    note("products", "MRP stored as text with rupee symbol", mrp_text, "Stripped symbol, cast to numeric")

    cat_key = p["category"].astype("string").str.strip().str.lower()
    split_cat = (cat_key == "skin care").sum()
    p["category"] = cat_key.map(lambda x: CATEGORY_MAP.get(x, x.title() if isinstance(x, str) else x))
    note("products", "Category split as 'Skincare' vs 'Skin Care'", split_cat, "Merged into Skincare")
    p["sub_category"] = _title(p["sub_category"])
    p["brand"] = _title(p["brand"])
    p["launch_date"] = _dates(p["launch_date"])
    p["discontinued_date"] = _dates(p["discontinued_date"])
    p["margin_pct"] = (p["mrp"] - p["unit_cost"]) / p["mrp"] * 100

    # ------------------------------------------------------------------- orders
    o = raw["orders"].copy()
    n = o.duplicated().sum()
    o = o.drop_duplicates()
    note("orders", "Exact duplicate rows", n, "Dropped")

    from_test = o["customer_id"].isin(test_ids)
    note("orders", "Orders belonging to internal test accounts", from_test.sum(), "Removed")
    o = o.loc[~from_test].copy()

    orphan = ~o["customer_id"].isin(set(c["customer_id"]))
    note("orders", "Orders with no matching customer record", orphan.sum(),
         "Removed (cannot be attributed to a customer)")
    o = o.loc[~orphan].copy()

    status_key = o["order_status"].astype("string").str.strip().str.lower()
    variant = (~status_key.isin(["delivered", "returned", "cancelled"])).sum()
    o["order_status"] = status_key.map(STATUS_MAP)
    note("orders", "Status casing/spelling variants (DELIVERED, Canceled, ...)", variant,
         "Mapped to Delivered / Returned / Cancelled")

    o["order_date"] = _dates(o["order_date"])
    o["order_channel"] = _title(o["order_channel"])
    o["payment_method"] = _title(o["payment_method"]).replace({"Cod": "COD", "Upi": "UPI"})
    note("orders", "Missing payment method", o["payment_method"].isna().sum(), "Left missing")
    o["is_delivered"] = o["order_status"] == "Delivered"
    o["is_returned"] = o["order_status"] == "Returned"

    # -------------------------------------------------------------- order items
    oi = raw["order_items"].copy()
    oi = oi.loc[oi["order_id"].isin(set(o["order_id"]))].copy()
    bad_qty = ~oi["quantity"].between(1, 10)
    note("order_items", "Impossible quantities (-1, 0, 22-99 units)", bad_qty.sum(),
         "Line removed from item-level analysis")
    oi = oi.loc[~bad_qty].copy()

    missing_price = oi["unit_price"].isna()
    mrp_lookup = p.set_index("product_id")["mrp"]
    oi.loc[missing_price, "unit_price"] = oi.loc[missing_price, "product_id"].map(mrp_lookup)
    note("order_items", "Missing unit price", missing_price.sum(),
         "Filled with the product MRP")
    oi["line_value"] = oi["quantity"] * oi["unit_price"]

    # ------------------------------------------------------------------ reviews
    r = raw["reviews"].copy()
    n = r.duplicated().sum()
    r = r.drop_duplicates()
    note("reviews", "Exact duplicate rows", n, "Dropped")
    r = r.loc[r["customer_id"].isin(set(c["customer_id"]))].copy()
    bad_rating = ~r["rating"].between(1, 5)
    note("reviews", "Ratings outside the 1-5 scale (0 stars)", bad_rating.sum(), "Removed")
    r = r.loc[~bad_rating].copy()
    r["review_date"] = _dates(r["review_date"])
    note("reviews", "Blank review text", r["review_text"].isna().sum(), "Kept; rating still usable")

    clean = {"customers": c, "products": p, "orders": o, "order_items": oi, "reviews": r}
    if "web_events" in raw:
        w = raw["web_events"].copy()
        w["event_ts"] = pd.to_datetime(w["event_ts"], format="mixed", utc=True, errors="coerce")
        w["event_type"] = w["event_type"].astype("string").str.strip().str.lower()
        w["device"] = _title(w["device"])
        clean["web_events"] = w

    return clean, pd.DataFrame(audit)
