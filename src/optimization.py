import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from .config import PROCESSED

def cluster_routes(df):
    # Route unit is product x region x ship mode x inferred current factory.
    route = (df.groupby(["Product Name", "Region", "Ship Mode", "origin_factory"], dropna=False)
             .agg(order_rows=("Row ID", "count"),
                  avg_lead_time_days=("lead_time_days", "mean"),
                  median_lead_time_days=("lead_time_days", "median"),
                  lead_time_std_days=("lead_time_days", "std"),
                  gross_profit_sum=("Gross Profit", "sum"),
                  sales_sum=("Sales", "sum"))
             .reset_index())
    route["lead_time_std_days"] = route["lead_time_std_days"].fillna(0)
    if len(route) >= 3:
        features = route[["avg_lead_time_days", "lead_time_std_days", "order_rows"]].copy()
        scaled = StandardScaler().fit_transform(features)
        n_clusters = min(3, max(2, len(route) // 4))
        route["route_cluster"] = KMeans(
            n_clusters=n_clusters, random_state=42, n_init=20
        ).fit_predict(scaled)
    else:
        route["route_cluster"] = 0
    route.to_csv(PROCESSED / "route_clusters.csv", index=False)
    return route

def product_profit_summary(df):
    summary = (df.groupby(["Product Name", "Division", "origin_factory"])
               .agg(order_rows=("Row ID", "count"), units=("Units", "sum"),
                    sales=("Sales", "sum"), gross_profit=("Gross Profit", "sum"),
                    cost=("Cost", "sum"), avg_lead_time_days=("lead_time_days", "mean"))
               .reset_index())
    summary["gross_margin_pct"] = 100 * summary["gross_profit"] / summary["sales"].replace(0, float("nan"))
    summary.to_csv(PROCESSED / "product_profit_summary.csv", index=False)
    return summary
