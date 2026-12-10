import json
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
from src.data import load_orders, build_audit
from src.config import FEATURES, MODELS, PROCESSED, REPORTS, FACTORIES
from src.optimization import cluster_routes, product_profit_summary

st.set_page_config(page_title="Factory Reallocation Optimizer", page_icon="🏭", layout="wide")
st.title("🏭 Factory Reallocation & Shipping Optimization")
st.caption("Nassau Candy Distributor | Analytics and scenario decision-support prototype")

@st.cache_data
def get_data():
    return load_orders()

try:
    df = get_data()
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

audit = build_audit(df)
if not (MODELS / "lead_time_model.joblib").exists():
    st.warning("Model artifact not found. Run `python run_pipeline.py` first.")
    st.stop()

model = joblib.load(MODELS / "lead_time_model.joblib")
metrics_path = PROCESSED / "model_evaluation.csv"
metrics_df = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
scenarios_path = PROCESSED / "factory_scenarios.csv"
scenarios = pd.read_csv(scenarios_path) if scenarios_path.exists() else pd.DataFrame()
routes_path = PROCESSED / "route_clusters.csv"
routes = pd.read_csv(routes_path) if routes_path.exists() else cluster_routes(df)
profit_path = PROCESSED / "product_profit_summary.csv"
profit = pd.read_csv(profit_path) if profit_path.exists() else product_profit_summary(df)

st.warning(
    "Data caveat: the supplied dates generate unusually long lead times. Current factory is inferred "
    "from the project mapping. Alternative-factory outputs are unvalidated counterfactual estimates; "
    "do not treat them as operational recommendations or measured savings."
)

tabs = st.tabs(["Overview", "Lead-time Models", "Route Clusters", "Factory Simulator", "Profit & Risk", "Reports"])

with tabs[0]:
    st.subheader("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Order-line records", f"{len(df):,}")
    c2.metric("Unique orders", f"{df['Order ID'].nunique():,}")
    c3.metric("Products", f"{df['Product Name'].nunique():,}")
    c4.metric("Factories (inferred)", f"{df['origin_factory'].nunique():,}")
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Sales", f"{df['Sales'].sum():,.2f}")
    c6.metric("Gross profit", f"{df['Gross Profit'].sum():,.2f}")
    c7.metric("Median lead time", f"{df['lead_time_days'].median():,.0f} days")
    c8.metric("Mean lead time", f"{df['lead_time_days'].mean():,.1f} days")
    st.markdown("#### Lead-time distribution")
    fig = px.histogram(df, x="lead_time_days", nbins=40, title="Observed lead time (days)")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Records by inferred current factory")
    factory_counts = df["origin_factory"].value_counts().rename_axis("Factory").reset_index(name="Order-line records")
    st.plotly_chart(px.bar(factory_counts, x="Factory", y="Order-line records"), use_container_width=True)
    with st.expander("Data-quality audit"):
        st.json(audit)

with tabs[1]:
    st.subheader("Regression model evaluation")
    if not metrics_df.empty:
        st.dataframe(metrics_df.round(3), use_container_width=True, hide_index=True)
        st.caption("MAE/RMSE are in days. R² can be negative when a model performs worse than predicting the test-set mean.")
    st.markdown("**Features:** product, inferred current factory, destination region and ship mode.")
    st.markdown("**Target:** Ship Date minus Order Date, parsed as DD-MM-YYYY.")
    st.error("The historical product-to-factory mapping has one factory per product. The model cannot learn a causal factory effect from this dataset.")
    st.markdown("#### Compare validation types")
    if not metrics_df.empty:
        fig = px.bar(metrics_df, x="model", y="MAE_days", color="validation", barmode="group",
                     title="Model MAE by validation strategy (lower is better)")
        st.plotly_chart(fig, use_container_width=True)

with tabs[2]:
    st.subheader("Route performance clusters")
    if not routes.empty:
        st.metric("Route groups", f"{len(routes):,}")
        st.plotly_chart(px.scatter(routes, x="order_rows", y="avg_lead_time_days",
                                   color=routes["route_cluster"].astype(str),
                                   size="order_rows", hover_data=["Product Name", "Region", "Ship Mode", "origin_factory"],
                                   labels={"color": "Cluster"},
                                   title="Route groups by volume and average lead time"), use_container_width=True)
        st.dataframe(routes.sort_values("avg_lead_time_days", ascending=False).head(30),
                     use_container_width=True, hide_index=True)
    st.caption("Clusters describe similarity in the observed data; they do not establish the cause of delays.")


with tabs[3]:
    st.subheader("Factory optimization simulator")

    products = sorted(df["Product Name"].unique())
    regions = sorted(df["Region"].unique())
    modes = sorted(df["Ship Mode"].unique())

    col1, col2, col3 = st.columns(3)
    selected_product = col1.selectbox("Product", products)
    selected_region = col2.selectbox("Destination region", regions)
    selected_mode = col3.selectbox("Ship mode", modes)

    # Speed-versus-profit preference control
    st.markdown("### Optimization preference")

    speed_priority = st.slider(
        "Speed priority versus historical profit context",
        min_value=0,
        max_value=100,
        value=70,
        step=5,
        help=(
            "100 means maximum priority for predicted lead time. "
            "0 means maximum attention to historical profit context. "
            "This is a preference setting, not a measured profit optimizer."
        )
    )

    profit_priority = 100 - speed_priority

    weight_col1, weight_col2 = st.columns(2)
    weight_col1.metric("Speed priority", f"{speed_priority}%")
    weight_col2.metric("Historical profit context priority", f"{profit_priority}%")

    product_records = df[df["Product Name"] == selected_product]
    current_factory = product_records["origin_factory"].mode().iloc[0]

    product_sales = float(product_records["Sales"].sum())
    product_gross_profit = float(product_records["Gross Profit"].sum())
    product_margin = (
        product_gross_profit / product_sales * 100
        if product_sales else 0
    )

    st.markdown("### Historical product profitability")

    profit_col1, profit_col2 = st.columns(2)
    profit_col1.metric(
        "Historical gross profit",
        f"{product_gross_profit:,.2f}"
    )
    profit_col2.metric(
        "Historical gross margin",
        f"{product_margin:.2f}%"
    )

    sample_rows = []

    for factory in sorted(df["origin_factory"].dropna().unique()):
        x = pd.DataFrame([{
            "Product Name": selected_product,
            "origin_factory": factory,
            "Region": selected_region,
            "Ship Mode": selected_mode
        }])

        predicted_time = float(model.predict(x)[0])

        sample_rows.append({
            "Factory": factory,
            "Predicted lead time (days)": predicted_time,
            "Current assignment": factory == current_factory,
            "Counterfactual": factory != current_factory
        })

    sim = pd.DataFrame(sample_rows).sort_values(
        "Predicted lead time (days)"
    )

    st.info(
        f"Current mapped assignment: **{current_factory}**. "
        "Predictions for alternative factories are extrapolations "
        "because historical examples do not exist for this product "
        "at those factories."
    )

    st.markdown("### Factory comparison")

    st.dataframe(
        sim,
        use_container_width=True,
        hide_index=True
    )

    baseline = float(
        sim.loc[
            sim["Current assignment"],
            "Predicted lead time (days)"
        ].iloc[0]
    )

    fastest = sim.iloc[0]
    modelled_difference = (
        baseline - float(fastest["Predicted lead time (days)"])
    )

    st.metric(
        "Modelled difference versus current assignment",
        f"{modelled_difference:+.1f} days",
        help=(
            "Difference between model predictions only. "
            "It is not a validated delivery-time reduction."
        )
    )

    st.markdown("### Decision-support interpretation")

    if speed_priority >= 70:
        st.write(
            "Your selected preference emphasizes delivery speed. "
            "The comparison is displayed in predicted lead-time order."
        )
    elif speed_priority <= 30:
        st.write(
            "Your selected preference emphasizes historical profit context. "
            "Factory-specific profit comparisons cannot be calculated "
            "with the available dataset."
        )
    else:
        st.write(
            "Your selected preference balances speed and historical "
            "profit context. Actual factory-level trade-offs remain "
            "unquantified."
        )

    st.warning(
        "The profit figures describe historical product performance, "
        "not the profit expected from assigning the product to another "
        "factory. Factory operating costs, shipping expenses, capacity "
        "and alternative-factory profit data are unavailable. "
        "Therefore, the slider changes the displayed decision preference "
        "but does not claim to calculate a profit-optimal factory."
    )

    st.caption(
        "Factory coordinates are supplied in the project brief, but "
        "customer coordinates and road-network distances are absent. "
        "No actual route distance or shipping-cost saving is calculated."
    )


with tabs[4]:
    st.subheader("Profit and risk panel")
    st.metric("Recorded gross profit", f"{df['Gross Profit'].sum():,.2f}")
    st.metric("Gross-profit-to-sales ratio", f"{100*df['Gross Profit'].sum()/df['Sales'].sum():.2f}%")
    st.markdown("#### Product-level historical gross profit")
    st.plotly_chart(px.bar(profit.sort_values("gross_profit", ascending=False),
                           x="Product Name", y="gross_profit", color="Division",
                           title="Historical gross profit by product"), use_container_width=True)
    st.dataframe(profit.sort_values("gross_margin_pct", ascending=False),
                 use_container_width=True, hide_index=True)
    st.error("Shipping expense, factory cost and capacity are unavailable. Actual profit impact, logistics savings and factory feasibility cannot be calculated.")

with tabs[5]:
    st.subheader("Project reports")
    for filename in ["research_report.md", "executive_summary.md"]:
        path = REPORTS / filename
        if path.exists():
            st.markdown(f"### {filename}")
            st.markdown(path.read_text(encoding="utf-8"))
    st.download_button("Download cleaned data CSV", df.to_csv(index=False).encode("utf-8"),
                       "cleaned_orders.csv", "text/csv")
    st.download_button("Download route clusters CSV", routes.to_csv(index=False).encode("utf-8"),
                       "route_clusters.csv", "text/csv")
    st.download_button("Download model evaluation CSV", metrics_df.to_csv(index=False).encode("utf-8"),
                       "model_evaluation.csv", "text/csv")
