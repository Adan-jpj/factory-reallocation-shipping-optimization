# Factory Reallocation & Shipping Optimization Recommendation System
**Case study: Nassau Candy Distributor**

A reproducible data-science project that audits order/shipping records, models observed shipping lead time, clusters product-region routes, and provides an interactive factory scenario simulator.

## Project contents

- `data/raw/orders.tsv` — original user-supplied dataset, copied without modification.
- `src/` — reusable data, modelling, clustering, scenario and reporting modules.
- `app.py` — Streamlit dashboard.
- `run_pipeline.py` — end-to-end analysis and model training.
- `reports/` — generated audit, model evaluation and research/executive reports.
- `tests/` — basic data and mapping checks.
- `requirements.txt` — Python dependencies.

## Important data limitations (read before interpreting results)

1. The supplied `Ship Date` values are retained exactly. Dates are parsed as `DD-MM-YYYY`. The resulting lead times are unusually long (roughly 904–1,642 days) and form three narrow bands. This is documented, not silently corrected.
2. The dataset has no recorded origin-factory column. Current factory is inferred from the project brief's product-to-factory mapping.
3. Each product is assigned to one current factory in the supplied mapping. Therefore, product and factory are confounded in the historical data. The dataset does **not** identify what would have happened if the same product had shipped from a different factory.
4. No customer latitude/longitude, road-route distance, shipping expense, factory capacity, production throughput, inventory, or service-level constraints are supplied.
5. Scenario predictions for alternative product-factory combinations are **exploratory model what-if estimates only**. They are not causal estimates and must not be presented as validated savings or operational instructions.
6. There is no shipping-cost field. Actual logistics cost savings and net profit impact cannot be calculated. Gross profit is reported as historical product economics only.

## Quick start (Windows PowerShell)

```powershell
# 1. Open this project folder in VS Code / PowerShell
cd factory_reallocation_shipping_optimization

# 2. Create and activate a virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# If PowerShell blocks activation, run this for the current terminal only:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Run the full data + modelling pipeline
python run_pipeline.py

# 5. Launch the dashboard
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## Reproducibility

- Random seed: `42`.
- The pipeline reads only `data/raw/orders.tsv`.
- It writes derived files under `data/processed/`, model artifacts under `models/`, and reports under `reports/`.
- Run `python run_pipeline.py` again after replacing the input dataset.
- The original source file is never overwritten.

## Main dashboard modules

1. Data overview and data-quality audit.
2. Lead-time model evaluation (random split and chronological holdout).
3. Route clustering.
4. Factory scenario simulator with an explicit extrapolation warning.
5. Historical profit and margin panel.
6. Recommendation dashboard with decision-support caveats.

## Deliverables

- Research report: `reports/research_report.md`
- Executive summary: `reports/executive_summary.md`
- Model evaluation: `reports/model_evaluation.csv`
- Data audit: `reports/data_quality_audit.json`
- Route clusters: `data/processed/route_clusters.csv`
- Scenario comparison: `data/processed/factory_scenarios.csv`

## Suggested submission note

This project is a decision-support prototype. It demonstrates the complete analytics workflow while distinguishing observed facts from assumptions. The scenario engine is deliberately labelled exploratory because the historical data contains no examples of the same product being assigned to multiple factories.
