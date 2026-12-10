import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from .config import FEATURES, TARGET, RANDOM_STATE, MODELS, PROCESSED

def make_preprocessor():
    categorical = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([("categorical", categorical, FEATURES)])

def model_candidates():
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=350, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.04, max_depth=2,
            loss="huber", random_state=RANDOM_STATE
        ),
    }

def metrics(y_true, y_pred):
    return {
        "MAE_days": float(mean_absolute_error(y_true, y_pred)),
        "RMSE_days": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }

def evaluate_models(df):
    X = df[FEATURES].copy()
    y = df[TARGET].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    rows = []
    fitted = {}
    for name, estimator in model_candidates().items():
        pipe = Pipeline([("preprocess", make_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({"validation": "random_holdout", "model": name, **metrics(y_test, pred)})
        fitted[name] = pipe

    # Chronological test: train on earlier order year(s), test on the latest year.
    years = df["Order Date"].dt.year
    unique_years = sorted(years.dropna().unique())
    temporal_rows = []
    temporal_models = {}
    if len(unique_years) >= 2:
        cutoff = unique_years[-1]
        train_mask = years < cutoff
        test_mask = years == cutoff
        for name, estimator in model_candidates().items():
            pipe = Pipeline([("preprocess", make_preprocessor()), ("model", estimator)])
            pipe.fit(X.loc[train_mask], y.loc[train_mask])
            pred = pipe.predict(X.loc[test_mask])
            row = {"validation": f"train_before_{cutoff}_test_{cutoff}", "model": name,
                   **metrics(y.loc[test_mask], pred)}
            temporal_rows.append(row)
            temporal_models[name] = pipe

    results = pd.DataFrame(rows + temporal_rows)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    results.to_csv(PROCESSED / "model_evaluation.csv", index=False)

    # Select by chronological MAE when available; otherwise random-holdout MAE.
    selection_rows = temporal_rows if temporal_rows else rows
    selected = min(selection_rows, key=lambda r: r["MAE_days"])
    selected_name = selected["model"]
    # Refit the selected candidate on all available records for dashboard scenarios.
    final_pipe = Pipeline([("preprocess", make_preprocessor()),
                           ("model", model_candidates()[selected_name])])
    final_pipe.fit(X, y)
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, MODELS / "lead_time_model.joblib")
    metadata = {
        "selected_candidate_by_validation_mae": selected_name,
        "selection_validation": selected["validation"],
        "selection_metrics": {k: selected[k] for k in ["MAE_days", "RMSE_days", "R2"]},
        "warning": "Candidate selection is not evidence of reliable future prediction. Inspect temporal metrics and extrapolation warning.",
        "features": FEATURES,
        "target": TARGET,
    }
    (MODELS / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return results, metadata

def predict_scenarios(df, model):
    products = sorted(df["Product Name"].dropna().unique())
    factories = sorted(df["origin_factory"].dropna().unique())
    regions = sorted(df["Region"].dropna().unique())
    modes = sorted(df["Ship Mode"].dropna().unique())
    rows = []
    for product in products:
        product_rows = df[df["Product Name"] == product]
        current_factory = product_rows["origin_factory"].mode().iloc[0]
        for region in regions:
            for mode in modes:
                for factory in factories:
                    sample = pd.DataFrame([{
                        "Product Name": product, "origin_factory": factory,
                        "Region": region, "Ship Mode": mode
                    }])
                    predicted = float(model.predict(sample)[0])
                    rows.append({
                        "Product Name": product, "current_factory": current_factory,
                        "candidate_factory": factory, "Region": region, "Ship Mode": mode,
                        "predicted_lead_time_days": predicted,
                        "is_current_assignment": factory == current_factory,
                        "is_counterfactual_unobserved": factory != current_factory,
                        "interpretation": "Exploratory estimate; alternative product-factory pairing is not represented in historical training data."
                    })
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED / "factory_scenarios.csv", index=False)
    return out
