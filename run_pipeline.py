from src.data import load_orders, save_clean_data
from src.modeling import evaluate_models, predict_scenarios
from src.optimization import cluster_routes, product_profit_summary
from src.reports import write_reports
from src.config import MODELS, PROCESSED, REPORTS

def main():
    for folder in [MODELS, PROCESSED, REPORTS]:
        folder.mkdir(parents=True, exist_ok=True)

    df = load_orders()
    audit = save_clean_data(df)
    metrics_df, metadata = evaluate_models(df)
    # Reload the saved pipeline so this is the same artifact the dashboard uses.
    import joblib
    model = joblib.load(MODELS / "lead_time_model.joblib")
    scenarios = predict_scenarios(df, model)
    routes = cluster_routes(df)
    profit = product_profit_summary(df)
    write_reports(df, audit, metrics_df, metadata, routes, profit)

    print("\\nPIPELINE COMPLETE")
    print(f"Rows: {len(df):,}")
    print(f"Lead time: {df['lead_time_days'].min()} to {df['lead_time_days'].max()} days")
    print("\\nModel evaluation:")
    print(metrics_df.round(3).to_string(index=False))
    print("\\nSelected candidate:", metadata["selected_candidate_by_validation_mae"])
    print("Reports:", REPORTS)
    print("Processed data:", PROCESSED)
    print("Dashboard: streamlit run app.py")

if __name__ == "__main__":
    main()
