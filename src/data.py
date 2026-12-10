import json
import numpy as np
import pandas as pd
from .config import RAW_DATA, PROCESSED, PRODUCT_TO_FACTORY

EXPECTED_COLUMNS = [
    "Row ID", "Order ID", "Order Date", "Ship Date", "Ship Mode",
    "Customer ID", "Country/Region", "City", "State/Province",
    "Postal Code", "Division", "Region", "Product ID", "Product Name",
    "Sales", "Units", "Gross Profit", "Cost",
]

def load_orders(path=RAW_DATA):
    df = pd.read_csv(path, sep="\t", dtype={"Postal Code": "string"})
    df = df.dropna(how="all").copy()
    missing_cols = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    # Explicitly preserve the supplied DD-MM-YYYY date interpretation.
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%d-%m-%Y", errors="raise")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%d-%m-%Y", errors="raise")
    df["lead_time_days"] = (df["Ship Date"] - df["Order Date"]).dt.days
    df["origin_factory"] = df["Product Name"].map(PRODUCT_TO_FACTORY)
    return df

def build_audit(df):
    lead = df["lead_time_days"]
    audit = {
        "rows": int(len(df)),
        "columns": int(df.shape[1] - 2),  # derived columns excluded from source-column count
        "source_columns": list(EXPECTED_COLUMNS),
        "missing_cells": int(df[EXPECTED_COLUMNS].isna().sum().sum()),
        "duplicate_full_rows": int(df[EXPECTED_COLUMNS].duplicated().sum()),
        "duplicate_row_ids": int(df["Row ID"].duplicated().sum()),
        "unmapped_products": sorted(df.loc[df["origin_factory"].isna(), "Product Name"].dropna().unique().tolist()),
        "date_format": "DD-MM-YYYY",
        "order_date_min": str(df["Order Date"].min().date()),
        "order_date_max": str(df["Order Date"].max().date()),
        "ship_date_min": str(df["Ship Date"].min().date()),
        "ship_date_max": str(df["Ship Date"].max().date()),
        "lead_time_days": {
            "count": int(lead.count()),
            "min": int(lead.min()),
            "p25": float(lead.quantile(.25)),
            "median": float(lead.median()),
            "mean": float(lead.mean()),
            "p75": float(lead.quantile(.75)),
            "max": int(lead.max()),
            "negative_or_zero": int((lead <= 0).sum()),
            "over_30_days": int((lead > 30).sum()),
            "distinct_values": int(lead.nunique()),
        },
        "sales_total": float(df["Sales"].sum()),
        "gross_profit_total": float(df["Gross Profit"].sum()),
        "cost_total": float(df["Cost"].sum()),
        "gross_profit_sales_ratio": float(df["Gross Profit"].sum() / df["Sales"].sum()),
        "gross_profit_equals_sales_minus_cost_mismatches": int(
            (~np.isclose(df["Gross Profit"], df["Sales"] - df["Cost"], atol=0.011)).sum()
        ),
        "records_by_order_year": {
            str(int(k)): int(v) for k, v in df["Order Date"].dt.year.value_counts().sort_index().items()
        },
        "lead_time_by_order_year": {
            str(int(year)): {
                "count": int(g["lead_time_days"].count()),
                "mean": float(g["lead_time_days"].mean()),
                "median": float(g["lead_time_days"].median()),
                "min": int(g["lead_time_days"].min()),
                "max": int(g["lead_time_days"].max()),
            }
            for year, g in df.groupby(df["Order Date"].dt.year)
        },
        "lead_time_bands": {
            "904-915 days": int(df["lead_time_days"].between(904, 915).sum()),
            "1269-1277 days": int(df["lead_time_days"].between(1269, 1277).sum()),
            "1634-1642 days": int(df["lead_time_days"].between(1634, 1642).sum()),
        },
        "limitations": [
            "Ship dates are retained exactly as supplied; resulting lead times are unusually long.",
            "Current factory is inferred from the project-brief product mapping.",
            "Product and factory are confounded: each product has one mapped current factory in historical data.",
            "No shipping cost, factory capacity, inventory, customer coordinates or road-distance data are supplied.",
        ],
    }
    return audit

def save_clean_data(df):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out.to_csv(PROCESSED / "cleaned_orders.csv", index=False)
    audit = build_audit(df)
    (PROCESSED / "data_quality_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit
