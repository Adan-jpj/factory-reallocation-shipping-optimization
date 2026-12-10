from pathlib import Path
import json
import pandas as pd
from .config import REPORTS, PROCESSED

def write_reports(df, audit, metrics_df, metadata, routes, profit):
    REPORTS.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(REPORTS / "model_evaluation.csv", index=False)
    (REPORTS / "data_quality_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    lead = df["lead_time_days"]
    factory_counts = df["origin_factory"].value_counts()
    division = df.groupby("Division")[["Sales", "Gross Profit", "Cost"]].sum()
    year_summary = df.assign(order_year=df["Order Date"].dt.year).groupby("order_year")["lead_time_days"].agg(
        ["count", "mean", "median", "min", "max"]
    )
    report = f"""# Research Report: Factory Reallocation & Shipping Optimization

## Abstract
This project analyzes {len(df):,} order-line records for Nassau Candy Distributor. It audits the supplied data, derives observed shipping lead time, evaluates three regression algorithms, clusters product-region routes, and builds an exploratory factory scenario simulator. The analysis preserves source dates and distinguishes observed performance from counterfactual assumptions.

## 1. Business problem
The project brief describes static factory assignments and seeks decision support for shipping lead time, factory reassignment, efficiency and profitability. The supplied data supports historical order/product/profit analysis and a lead-time target derived from the date fields. It does not contain direct factory origin, shipping expense, capacity, inventory or customer coordinates.

## 2. Data and preparation
- Records: {len(df):,}
- Source columns: 18
- Date interpretation: DD-MM-YYYY, as confirmed for the supplied file.
- Order dates: {df['Order Date'].min().date()} to {df['Order Date'].max().date()}.
- Ship dates: {df['Ship Date'].min().date()} to {df['Ship Date'].max().date()}.
- Missing source cells: {audit['missing_cells']}.
- Duplicate complete rows: {audit['duplicate_full_rows']}.
- Unmapped products: {len(audit['unmapped_products'])}.
- Lead-time range: {lead.min():.0f}–{lead.max():.0f} days; mean {lead.mean():.2f}; median {lead.median():.0f}.

### Critical date-pattern finding
All {int((lead > 30).sum()):,} records have lead times above 30 days. The observed lead times fall into narrow bands: {audit['lead_time_bands']}. No correction was applied because the user confirmed the dates are exactly as supplied. The results should therefore be interpreted as modelling the provided records, not as verified normal delivery durations.

### Year-wise lead time
{year_summary.to_markdown()}

## 3. Factory assignment
The source order table has no origin-factory column. Current factory was inferred from the product-to-factory mapping supplied in the project brief. Record counts by inferred factory:
{factory_counts.to_frame('order_rows').to_markdown()}

Each product maps to one current factory in the supplied mapping. This creates product/factory confounding and prevents the historical dataset from identifying the causal effect of changing a product's factory.

## 4. Modelling methodology
Target: `lead_time_days = Ship Date - Order Date`.
Features: product name, inferred current factory, destination region and ship mode.
Models: Linear Regression, Random Forest Regressor and Gradient Boosting Regressor.
Evaluation: 80/20 random holdout and chronological holdout (train on earlier order years, test on the latest year). MAE, RMSE and R² are reported in `model_evaluation.csv`.

### Model results
{metrics_df.round(3).to_markdown(index=False)}

Selected candidate by validation MAE: **{metadata['selected_candidate_by_validation_mae']}** ({metadata['selection_validation']}). This is a candidate for demonstration, not a claim that the model is operationally reliable. Negative R² or a large temporal error indicates that the model does not generalize well.

## 5. Route clustering
Routes are grouped by product, region, ship mode and inferred current factory. K-means clustering uses average lead time, lead-time standard deviation and record count. Results are saved to `data/processed/route_clusters.csv`. Clusters are descriptive groupings, not proof of congestion causes.

## 6. Scenario simulation and recommendation logic
The simulator generates candidate predictions for each product/factory/region/ship-mode combination. Alternative factory assignments are unobserved counterfactuals because the historical mapping assigns each product to only one factory. These outputs are labelled exploratory and must not be treated as causal predictions or implementation-ready recommendations.

## 7. Profit and KPI interpretation
Total sales: {df['Sales'].sum():,.2f}. Total recorded gross profit: {df['Gross Profit'].sum():,.2f}. Overall gross-profit-to-sales ratio: {100*df['Gross Profit'].sum()/df['Sales'].sum():.2f}%.
The dataset has no shipping expense or cost-to-serve field; therefore actual shipping savings, net profit impact, and profit change after reassignment are not estimable. Historical gross profit and margin are shown as context only.

KPI definitions used:
- Lead-time reduction: may be computed only as a difference between model scenario estimates; exploratory, not validated.
- Profit impact stability: not estimable as a reassignment effect; historical gross-profit variation can be displayed separately.
- Scenario confidence: qualitative/heuristic warning based on data support and validation; not a calibrated probability.
- Recommendation coverage: share of products for which a scenario row can be generated; this does not mean recommendations are validated.

## 8. Limitations and next data needed
To validate factory reallocation, collect: actual factory ID per shipment; repeated product-factory assignments across factories; customer coordinates or verified destination geocodes; actual carrier/service and transit timestamps; shipping cost; factory capacity, production time, inventory, labor and service constraints; and a reliable measure of on-time delivery.

## 9. Conclusion
The project provides a reproducible analytics workflow and an interactive decision-support prototype. The current data supports descriptive analysis and an initial lead-time modelling exercise, but it is insufficient to make causal factory-reallocation claims or calculate real logistics savings. The dashboard deliberately exposes these limitations to prevent misleading operational decisions.
"""
    (REPORTS / "research_report.md").write_text(report, encoding="utf-8")

    exec_summary = f"""# Executive Summary
## Factory Reallocation & Shipping Optimization — Nassau Candy Distributor

### Purpose
Provide a data-driven prototype to examine historical shipping lead times, compare model approaches, group route performance and explore factory-assignment scenarios.

### Dataset snapshot
- {len(df):,} order-line records and {df['Order ID'].nunique():,} unique orders.
- Order dates: {df['Order Date'].min().date()} to {df['Order Date'].max().date()}.
- Total sales: {df['Sales'].sum():,.2f}.
- Recorded gross profit: {df['Gross Profit'].sum():,.2f}.

### Main finding
The supplied dates produce lead times of {lead.min():.0f} to {lead.max():.0f} days (median {lead.median():.0f}). The values form three narrow bands and all exceed 30 days. Dates were retained exactly as provided. These patterns require business validation before the lead-time metric can be interpreted as ordinary transit time.

### Model and decision support
Three regression models are compared using random and chronological validation. The model with the lowest selected validation MAE is {metadata['selected_candidate_by_validation_mae']}, but the evaluation table and dashboard must be consulted before relying on it. The project does not claim validated future accuracy.

### Reallocation caution
Current factory assignments are inferred from the project brief. Each product is mapped to one factory, so the data cannot establish what would happen if a product were moved to another factory. Alternative-factory scores are exploratory scenario outputs only.

### Financial interpretation
Historical gross profit is available, but shipping cost, factory operating cost and capacity are not. Actual logistics savings or net profit impact cannot be calculated from this dataset.

### Recommended next steps for management
1. Validate the source date-generation and operational meaning of the ship dates.
2. Add actual factory ID and shipping-cost data to each shipment.
3. Record product-factory combinations across multiple factories before causal reassignment analysis.
4. Add factory capacity, inventory and customer-location data.
5. Pilot any future recommendation on a controlled subset and compare observed outcomes.

**Decision:** Use this dashboard for exploratory analysis and data-gap identification. Do not use its counterfactual factory scores as an instruction to reassign production or shipping.
"""
    (REPORTS / "executive_summary.md").write_text(exec_summary, encoding="utf-8")
